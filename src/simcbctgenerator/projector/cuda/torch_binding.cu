// PyTorch ownership and launch bindings; the projection kernels are unchanged.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include "simple_project_kernel.cu"
#include "polychromatic_project_kernel.cu"
#include "project_backward.cuh"

static void check_cuda_float(const torch::Tensor& tensor, const char* name) {
    TORCH_CHECK(tensor.is_cuda() && tensor.scalar_type() == torch::kFloat32 &&
                tensor.is_contiguous(),
                name, " must be contiguous CUDA float32");
}

class TextureProjector {
public:
    explicit TextureProjector(torch::Tensor volume)
        : device_(volume.device()), shape_(volume.sizes().vec()) {
        check_volume(volume);
        c10::cuda::CUDAGuard guard(device_);
        auto channel = cudaCreateChannelDesc<float>();
        C10_CUDA_CHECK(cudaMalloc3DArray(&array_, &channel,
            make_cudaExtent(shape_[2], shape_[1], shape_[0])));
        cudaResourceDesc resource{};
        resource.resType = cudaResourceTypeArray;
        resource.res.array.array = array_;
        cudaTextureDesc descriptor{};
        descriptor.addressMode[0] = cudaAddressModeClamp;
        descriptor.addressMode[1] = cudaAddressModeClamp;
        descriptor.addressMode[2] = cudaAddressModeClamp;
        descriptor.filterMode = cudaFilterModePoint;
        descriptor.readMode = cudaReadModeElementType;
        C10_CUDA_CHECK(cudaCreateTextureObject(&texture_, &resource, &descriptor, nullptr));
        C10_CUDA_CHECK(cudaEventCreateWithFlags(&ready_, cudaEventDisableTiming));
        update(volume);
    }

    ~TextureProjector() {
        c10::cuda::CUDAGuard guard(device_);
        // Do not destroy the texture while an asynchronous projection uses it.
        cudaEventSynchronize(ready_);
        cudaDestroyTextureObject(texture_);
        cudaFreeArray(array_);
        cudaEventDestroy(ready_);
    }

    void update(torch::Tensor volume) {
        check_volume(volume);
        c10::cuda::CUDAGuard guard(device_);
        auto stream = at::cuda::getCurrentCUDAStream();
        C10_CUDA_CHECK(cudaStreamWaitEvent(stream, ready_, 0));
        cudaMemcpy3DParms copy{};
        copy.srcPtr = make_cudaPitchedPtr(volume.data_ptr<float>(),
            shape_[2] * sizeof(float), shape_[2], shape_[1]);
        copy.dstArray = array_;
        copy.extent = make_cudaExtent(shape_[2], shape_[1], shape_[0]);
        copy.kind = cudaMemcpyDeviceToDevice;
        C10_CUDA_CHECK(cudaMemcpy3DAsync(&copy, stream));
        C10_CUDA_CHECK(cudaEventRecord(ready_, stream));
    }

    torch::Tensor project(torch::Tensor geometry, int height, int width,
                          float step, float distance, int threads,
                          torch::Tensor spectrum, float t1, float t2) {
        check_tensor(geometry);
        check_tensor(spectrum);
        TORCH_CHECK(geometry.numel() == 33, "geometry must contain 33 floats");
        TORCH_CHECK(spectrum.dim() == 2 && spectrum.size(0) == 3,
                    "spectrum must have shape (3, bins)");
        TORCH_CHECK(height > 0 && width > 0 && step > 0 && distance > 0,
                    "positive detector dimensions, step, and cutoff required");
        TORCH_CHECK(threads > 0 && threads <= 32, "threads must be in [1, 32]");
        c10::cuda::CUDAGuard guard(device_);
        auto stream = at::cuda::getCurrentCUDAStream();
        C10_CUDA_CHECK(cudaStreamWaitEvent(stream, ready_, 0));
        // Preserve the kernel's column-major detector layout without a copy.
        auto output = torch::empty({width, height}, geometry.options());
        auto g = geometry.data_ptr<float>();
        dim3 block(threads, threads);
        dim3 grid((width + threads - 1) / threads, (height + threads - 1) / threads);
        if (spectrum.size(1) == 0) {
            simple_project_kernel<<<grid, block, 0, stream>>>(
                width, height, step, g, g+1, g+2, g+3, g+4, g+5,
                g+6, g+7, g+8, 0, 0, 0, g+9, g+10, g+11,
                distance, g+12, g+21, texture_, output.data_ptr<float>());
        } else {
            auto s = spectrum.data_ptr<float>();
            int bins = spectrum.size(1);
            polychromatic_project_kernel<<<grid, block, 0, stream>>>(
                width, height, step, g, g+1, g+2, g+3, g+4, g+5,
                g+6, g+7, g+8, 0, 0, 0, g+9, g+10, g+11,
                distance, g+12, g+21, texture_, output.data_ptr<float>(),
                s, s+bins, s+2*bins, bins, t1, t2);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        C10_CUDA_CHECK(cudaEventRecord(ready_, stream));
        return output.transpose(0, 1);
    }

private:
    void check_tensor(const torch::Tensor& tensor) const {
        check_cuda_float(tensor, "tensor");
        TORCH_CHECK(tensor.device() == device_,
                    "expected contiguous CUDA float32 on the texture's device");
        TORCH_CHECK(!tensor.requires_grad(),
                    "pass detached tensors to the texture; autograd is driven from Python");
    }
    void check_volume(const torch::Tensor& volume) const {
        check_tensor(volume);
        TORCH_CHECK(volume.dim() == 3 && volume.sizes().vec() == shape_,
                    "volume must have the original ZYX shape");
    }
    c10::Device device_;
    std::vector<int64_t> shape_;
    cudaArray_t array_ = nullptr;
    cudaTextureObject_t texture_ = 0;
    cudaEvent_t ready_ = nullptr;
};

std::vector<torch::Tensor> project_backward(
    torch::Tensor volume, torch::Tensor geometry, torch::Tensor upstream,
    float step, float distance, int threads, torch::Tensor spectrum,
    float t1, float t2, bool volume_gradient, bool pose_gradient) {
    check_cuda_float(volume, "volume");
    check_cuda_float(geometry, "geometry");
    check_cuda_float(upstream, "upstream");
    check_cuda_float(spectrum, "spectrum");
    TORCH_CHECK(volume.dim() == 3, "volume must be a ZYX volume");
    TORCH_CHECK(geometry.numel() == 33, "geometry must contain 33 floats");
    TORCH_CHECK(upstream.dim() == 2, "upstream must have shape (height, width)");
    TORCH_CHECK(spectrum.dim() == 2 && spectrum.size(0) == 3,
                "spectrum must have shape (3, bins)");
    TORCH_CHECK(step > 0 && distance > 0, "positive step and cutoff required");
    TORCH_CHECK(threads > 0 && threads <= 32, "threads must be in [1, 32]");
    c10::cuda::CUDAGuard guard(volume.device());
    // Unrequested gradients stay empty so no full-size buffer is cleared.
    auto empty = std::vector<int64_t>{0};
    auto grad_volume = torch::zeros(
        volume_gradient ? volume.sizes().vec() : empty, volume.options());
    auto grad_geometry = torch::zeros(
        pose_gradient ? geometry.sizes().vec() : empty, geometry.options());
    int height = upstream.size(0), width = upstream.size(1);
    dim3 block(threads, threads);
    dim3 grid((width + threads - 1) / threads, (height + threads - 1) / threads);
    project_backward_kernel<<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
        volume.data_ptr<float>(), geometry.data_ptr<float>(), upstream.data_ptr<float>(),
        volume_gradient ? grad_volume.data_ptr<float>() : nullptr,
        pose_gradient ? grad_geometry.data_ptr<float>() : nullptr,
        width, height, volume.size(2), volume.size(1), volume.size(0), step, distance,
        spectrum.data_ptr<float>(), spectrum.size(1), t1, t2);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {grad_volume, grad_geometry};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("backward", &project_backward);
    pybind11::class_<TextureProjector>(module, "TextureProjector")
        .def(pybind11::init<torch::Tensor>())
        .def("update", &TextureProjector::update)
        .def("project", &TextureProjector::project);
}

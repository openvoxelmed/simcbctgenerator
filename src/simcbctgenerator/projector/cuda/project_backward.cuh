// Exact nearest-sample CT adjoint and optional trilinear camera surrogate.
// Forward kernels remain unchanged. Backward reads the saved tensor, never a
// texture that may have been replaced by a later forward call.

__device__ int voxel_index(float x, float y, float z, int w, int h, int d) {
    int ix = max(0, min(w - 1, int(floorf(x))));
    int iy = max(0, min(h - 1, int(floorf(y))));
    int iz = max(0, min(d - 1, int(floorf(z))));
    return (iz * h + iy) * w + ix;
}

__device__ float3 trilinear_gradient(const float* volume, float x, float y, float z,
                                    int w, int h, int d) {
    // Convert unnormalized texture coordinates to voxel-centre coordinates.
    x -= 0.5f; y -= 0.5f; z -= 0.5f;
    float bx = floorf(x), by = floorf(y), bz = floorf(z);
    float fx = x - bx, fy = y - by, fz = z - bz;
    float3 gradient = make_float3(0, 0, 0);
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                int index = voxel_index(bx+i, by+j, bz+k, w, h, d);
                float value = volume[index];
                float wx = i ? fx : 1-fx;
                float wy = j ? fy : 1-fy;
                float wz = k ? fz : 1-fz;
                gradient.x += value * (i ? 1.f : -1.f) * wy * wz;
                gradient.y += value * wx * (j ? 1.f : -1.f) * wz;
                gradient.z += value * wx * wy * (k ? 1.f : -1.f);
            }
        }
    }
    return gradient;
}

__device__ float bone_fraction(float density, float t1, float t2) {
    if (density <= t1) return 0.f;
    if (density >= t2) return 1.f;
    return (density - t1) * (1.f / (t2 - t1));
}

__global__ void project_backward_kernel(
    const float* volume, const float* g, const float* upstream,
    float* grad_volume, float* grad_geometry, int width, int height,
    int w, int h, int d, float step, float cutoff,
    const float* spectrum, int bins, float t1, float t2) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (col >= width || row >= height) return;
    float weight = upstream[row * width + col] * step;
    if (weight == 0.f) return;
    float u = col + 0.5f, v = row + 0.5f;
    float ray[3] = {
        u*g[12] + v*g[13] + g[14],
        u*g[15] + v*g[16] + g[17],
        u*g[18] + v*g[19] + g[20]};
    float norm = sqrtf(ray[0]*ray[0] + ray[1]*ray[1] + ray[2]*ray[2]);
    if (norm == 0.f) return;
    ray[0] /= norm; ray[1] /= norm; ray[2] /= norm;
    float direction[3];
    #pragma unroll
    for (int k = 0; k < 3; ++k)
        direction[k] = g[21+4*k]*ray[0] + g[22+4*k]*ray[1] + g[23+4*k]*ray[2];

    float entry = 0.f, exit = cutoff;
    int entry_axis = -1;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        if (direction[k] != 0.f) {
            float reciprocal = 1.f / direction[k];
            float a = (g[k] - g[9+k]) * reciprocal;
            float b = (g[3+k] - g[9+k]) * reciprocal;
            float near = fminf(a, b);
            if (near > entry) { entry = near; entry_axis = k; }
            exit = fminf(exit, fmaxf(a, b));
        } else if (g[9+k] < g[k] || g[9+k] > g[3+k]) {
            return;
        }
    }
    if (entry >= exit) return;
    int count = int(ceilf((exit - entry) / step));

    // For spectral projection, first recover the two path integrals and their
    // adjoints. This includes the forward transmission clamp.
    float water_adjoint = 1.f, bone_adjoint = 1.f;
    if (bins > 0) {
        float water = 0.f, bone = 0.f, alpha = entry;
        for (int n = 0; n < count; ++n) {
            float x = g[9] + alpha*direction[0] + 0.5f;
            float y = g[10] + alpha*direction[1] + 0.5f;
            float z = g[11] + alpha*direction[2] + 0.5f;
            float density = fmaxf(volume[voxel_index(x, y, z, w, h, d)], 0.f);
            float f = bone_fraction(density, t1, t2);
            water += density * (1.f - f);
            bone += density * f;
            alpha += step;
        }
        water *= step; bone *= step;
        float transmission = 0.f;
        water_adjoint = 0.f; bone_adjoint = 0.f;
        for (int k = 0; k < bins; ++k) {
            float value = spectrum[k] * expf(-(
                water*spectrum[bins+k] + bone*spectrum[2*bins+k]));
            transmission += value;
            water_adjoint += value * spectrum[bins+k];
            bone_adjoint += value * spectrum[2*bins+k];
        }
        if (transmission <= 1e-10f) return;
        water_adjoint /= transmission;
        bone_adjoint /= transmission;
    }

    float gs[3] = {0, 0, 0}, gd[3] = {0, 0, 0};
    float entry_adjoint = 0.f;
    float alpha = entry;
    int previous = -1, visits = 0;
    float previous_weight = 0.f;
    for (int n = 0; n < count; ++n) {
        // Identical arithmetic and repeated float32 stepping to forward.
        float x = g[9] + alpha*direction[0] + 0.5f;
        float y = g[10] + alpha*direction[1] + 0.5f;
        float z = g[11] + alpha*direction[2] + 0.5f;
        int index = voxel_index(x, y, z, w, h, d);
        float sample_weight = weight;
        if (bins > 0) {
            float density = volume[index];
            float f = bone_fraction(fmaxf(density, 0.f), t1, t2);
            float df = (density > t1 && density < t2) ? 1.f/(t2-t1) : 0.f;
            sample_weight *= density > 0.f ?
                water_adjoint*(1.f-f-density*df) + bone_adjoint*(f+density*df) : 0.f;
        }
        if (grad_volume) {
            // Combine repeated visits to the same voxel before atomic scatter.
            if (index != previous) {
                if (visits) atomicAdd(grad_volume + previous, visits * previous_weight);
                previous = index; visits = 0; previous_weight = sample_weight;
            }
            ++visits;
        }
        if (grad_geometry) {
            float3 spatial = trilinear_gradient(volume, x, y, z, w, h, d);
            float q[3] = {spatial.x*sample_weight, spatial.y*sample_weight, spatial.z*sample_weight};
            #pragma unroll
            for (int k = 0; k < 3; ++k) {
                gs[k] += q[k];
                gd[k] += alpha*q[k];
                entry_adjoint += direction[k]*q[k];
            }
        }
        alpha += step;
    }
    if (grad_volume && visits)
        atomicAdd(grad_volume + previous, visits * previous_weight);
    if (!grad_geometry) return;

    // A changing entry point moves every sample. The discrete sample count is
    // held fixed; at box ties and count transitions the surrogate is one-sided.
    if (entry_axis >= 0) {
        gs[entry_axis] -= entry_adjoint / direction[entry_axis];
        gd[entry_axis] -= entry_adjoint * entry / direction[entry_axis];
    }
    float gr[3];
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        atomicAdd(grad_geometry + 9+k, gs[k]);
        gr[k] = g[21+k]*gd[0] + g[25+k]*gd[1] + g[29+k]*gd[2];
    }
    float parallel = gr[0]*ray[0] + gr[1]*ray[1] + gr[2]*ray[2];
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        float raw_adjoint = (gr[k] - ray[k]*parallel) / norm;
        atomicAdd(grad_geometry + 12+3*k, raw_adjoint*u);
        atomicAdd(grad_geometry + 13+3*k, raw_adjoint*v);
        atomicAdd(grad_geometry + 14+3*k, raw_adjoint);
    }
}

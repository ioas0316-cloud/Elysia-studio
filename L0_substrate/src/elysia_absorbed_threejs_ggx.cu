// Autonomously absorbed by Elysia from external mrdoob/three.js (121K stars)
// Source: src/renderers/shaders/ShaderChunk/lights_physical_pars_fragment.glsl.js
#define RECIPROCAL_PI 0.3183098861837907f
#define EPSILON 1e-6f
__device__ __forceinline__ float pow2(const float x) { return x * x; }

__device__ __forceinline__ float D_GGX( const float alpha, const float dotNH ) {

	float a2 = pow2( alpha );

	float denom = pow2( dotNH ) * ( a2 - 1.0 ) + 1.0; // avoid alpha = 0 with dotNH = 1

	return RECIPROCAL_PI * a2 / pow2( denom );

}

__device__ __forceinline__ float V_GGX_SmithCorrelated( const float alpha, const float dotNL, const float dotNV ) {

	float a2 = pow2( alpha );
	float gv = dotNL * sqrtf( a2 + ( 1.0 - a2 ) * pow2( dotNV ) );
	float gl = dotNV * sqrtf( a2 + ( 1.0 - a2 ) * pow2( dotNL ) );

	return 0.5 / fmaxf( gv + gl, EPSILON );

}

extern "C" __global__ void k_absorbed_threejs_ggx_brdf(
    const float* alpha, const float* dotNH, const float* dotNL, const float* dotNV,
    float* out_D, float* out_V, float* out_spec, int N
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float D = D_GGX(alpha[i], dotNH[i]);
    float V = V_GGX_SmithCorrelated(alpha[i], dotNL[i], dotNV[i]);
    out_D[i] = D;
    out_V[i] = V;
    out_spec[i] = D * V;
}

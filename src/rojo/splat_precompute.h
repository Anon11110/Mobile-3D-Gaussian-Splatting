#pragma once

#include <array>
#include <cstdint>
#include <rojoRHI/RHI.h>

namespace msplat::rojo
{

// Per-splat inputs, the buffers that SplatScene fills.
struct SplatInputs
{
	rojoRHI::Addr positions;            // PackedPosition per splat: float3 pos + (half opacity | uint16 meshIndex)
	rojoRHI::Addr quatScale;            // PackedQuatScale per splat: float3 scale + uint32 smallest-three quat
	rojoRHI::Addr colors;               // uint2 per splat: half RGBA
	rojoRHI::Addr shRest;               // MXINT8 AoSoA-32 blocks; unused when shDegree is 0
	rojoRHI::Addr modelMatrices;        // column-major float4x4 per mesh
	uint32_t      count    = 0;
	uint32_t      shDegree = 0;        // 0 to 3; higher values count as 3
};

// Camera and splat settings, laid out as the shader reads them. Matrices are in glm order.
// Clip space is +y up, and focal is projection[0][0] * viewport[0] / 2 and projection[1][1] * viewport[1] / 2
// with their signs. projection[1][1] may have either sign. A negative one puts world +y at the bottom of the
// image, as app::Camera's does (see MakeSplatFrame).
struct SplatFrame
{
	float    view[16];
	float    projection[16];
	float    cameraPos[4];
	float    viewport[2];
	float    focal[2];
	float    splatScale;
	float    alphaCullThreshold;
	float    maxSplatRadius;
	uint32_t enableSplatFilter;
	float    screenRotation[4];
	float    basisViewport[2];
	float    inverseFocalAdj;
	uint32_t sortAscending;                            // 0 = far-to-near, 1 = near-to-far
	float    shLodPixels       = 0.0f;                 // Adaptive SH degree LOD threshold in pixels; 0 disables (full SH degree)
	float    ellipseTightness  = 1.0f;                 // Mahalanobis threshold multiplier in [0.25, 1.0] (1.0 = reference)
	float    transmittanceStop = 1.0f / 255.0f;        // Early transmittance termination threshold in [1/255, 0.1]
	float    foveaCenter[2]    = {0.5f, 0.5f};         // Normalized gaze center in [0, 1]^2
	float    foveaInnerRadius  = 0.0f;                 // Aspect-normalized 1x1 fovea radius (0 disables foveation)
	float    foveaOuterRadius  = 0.0f;                 // Aspect-normalized 2x1 mid-ring outer radius (beyond = 2x2)
	uint32_t foveationFlags    = 0u;                   // Bit 0: foveation zone visualization overlay
};

// Culls and projects splats. Visible splats are written densely, in no particular order.
class SplatPrecompute
{
  public:
	static rojoRHI::Result<SplatPrecompute> Create(rojoRHI::Device &device, uint32_t maxSplats);
	void                                    Destroy(rojoRHI::Device &device);

	// The most splats the pass can take at this SH degree on this device: what one dispatch covers, and what
	// one buffer holds and one address reaches of the RasterSplats and, above degree 0, of the SH data. Create
	// checks the degree 0 limit only, so the caller checks the limit for its scene's degree.
	static uint32_t MaxSplats(const rojoRHI::Device &device, uint32_t shDegree);
	static uint32_t MaxSplats(const rojoRHI::Limits &limits, uint32_t shDegree);

	// A second set of the outputs, so that one can be read while the next is written. SetSlot picks the set
	// that RasterSplats, DrawArgs and Record use; it is 0 until then. When AddSlot fails, nothing is added.
	rojoRHI::Result<void> AddSlot(rojoRHI::Device &device);
	void                  RemoveSlot(rojoRHI::Device &device);
	void                  SetSlot(uint32_t slot)
	{
		m_slot = slot;
	}

	// Outputs: one RasterSplat per visible splat, and one DrawIndexedIndirectArgs that draws them.
	rojoRHI::Buffer RasterSplats() const
	{
		return m_rasterSplats[m_slot];
	}
	rojoRHI::Buffer DrawArgs() const
	{
		return m_drawArgs[m_slot];
	}
	// Total GPU buffer bytes currently allocated across active slots.
	uint64_t GpuMemoryBytes() const
	{
		return m_slotBytes[0] + m_slotBytes[1];
	}

	// Records the pass on a graphics or compute list, outside a render pass. inputs.count is at most maxSplats
	// and MaxSplats(device, inputs.shDegree).
	// `pairs` receives uint2(depth key, RasterSplat index) per visible splat and `count` receives their number.
	// Both need BufferUsage::ShaderWrite, and `pairs` holds maxSplats elements.
	// With `keepOrder` nothing is compacted: record i is that of splat i, a culled splat's draws nothing, `pairs`
	// is left alone and `count` receives inputs.count. The draw arguments then draw all splats.
	//
	// Before the call, the caller makes the inputs visible to compute shader reads, and orders earlier uses
	// of `count`, `pairs` and the outputs before this list's copy and compute work. After it, the caller makes
	// all four visible to the stages that read them; all are last written by compute shaders. The pass declares its
	// accesses to these four to the validation tracker, but not to the inputs, which it knows only by address.
	// A caller that writes the inputs on the GPU can declare them with declareAccess just before Record.
	void Record(rojoRHI::Device &device, rojoRHI::CommandList &list, const SplatInputs &inputs, const SplatFrame &frame, rojoRHI::Buffer pairs, rojoRHI::Buffer count,
	            bool keepOrder = false);

  private:
	// The outputs of one slot, made together
	rojoRHI::Result<void> CreateOutputs(rojoRHI::Device &device, uint32_t slot);

	uint32_t                         m_maxSplats = 0;
	std::array<rojoRHI::Pipeline, 4> m_precompute;        // One per SH degree
	rojoRHI::Pipeline                m_writeDrawArgs;
	std::array<rojoRHI::Buffer, 2>   m_rasterSplats;        // Per slot
	std::array<rojoRHI::Buffer, 2>   m_drawArgs;            // Per slot
	std::array<uint64_t, 2>          m_slotBytes{};
	uint32_t                         m_slot = 0;
};

}        // namespace msplat::rojo

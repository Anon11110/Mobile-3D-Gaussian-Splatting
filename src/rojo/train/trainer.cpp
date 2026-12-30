#include "trainer.h"

namespace msplat::rojo::train
{

rojoRHI::Result<Trainer> Trainer::Create(rojoRHI::Device &, const TrainConfig &, const TrainInitData &,
                                         const TrainDatasetView &)
{
	return std::unexpected(rojoRHI::Error{rojoRHI::ErrorCategory::Unsupported, "Trainer::Create not yet implemented (Track 3)"});
}

void Trainer::Destroy(rojoRHI::Device &)
{}

rojoRHI::Result<TrainMetrics> Trainer::RunSteps(rojoRHI::Device &, uint32_t)
{
	return std::unexpected(rojoRHI::Error{rojoRHI::ErrorCategory::Unsupported, "Trainer::RunSteps not yet implemented (Track 3)"});
}

rojoRHI::Result<TrainEvalMetrics> Trainer::Evaluate(rojoRHI::Device &, uint32_t)
{
	return std::unexpected(rojoRHI::Error{rojoRHI::ErrorCategory::Unsupported, "Trainer::Evaluate not yet implemented (Track 3)"});
}

rojoRHI::Result<TrainInitData> Trainer::ExtractSplats(rojoRHI::Device &) const
{
	return std::unexpected(rojoRHI::Error{rojoRHI::ErrorCategory::Unsupported, "Trainer::ExtractSplats not yet implemented (Track 3)"});
}

uint64_t Trainer::GpuMemoryBytes() const
{
	return m_buffers.GpuMemoryBytes() + m_loss.GpuMemoryBytes() + m_densify.GpuMemoryBytes();
}

}        // namespace msplat::rojo::train

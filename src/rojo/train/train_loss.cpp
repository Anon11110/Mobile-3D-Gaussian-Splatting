#include "train_loss.h"
#include "RojoShaders.h"

namespace msplat::rojo::train
{

rojoRHI::Result<TrainLoss> TrainLoss::Create(rojoRHI::Device &, uint32_t, uint32_t)
{
	(void) rojoRHI::embedded::kTrainLossLibrary;
	return std::unexpected(rojoRHI::Error{rojoRHI::ErrorCategory::Unsupported, "TrainLoss::Create not yet implemented (Track 2)"});
}

void TrainLoss::Destroy(rojoRHI::Device &)
{}

void TrainLoss::Record(rojoRHI::Device &, rojoRHI::CommandList &, const TrainBuffers &, rojoRHI::Buffer, uint64_t,
                       uint32_t, uint32_t, const TrainLossParams &)
{}

void TrainLoss::RecordReadback(rojoRHI::CommandList &, uint32_t)
{}

TrainLossMetrics TrainLoss::ReadMetrics(rojoRHI::Device &, uint32_t) const
{
	return {};
}

}        // namespace msplat::rojo::train

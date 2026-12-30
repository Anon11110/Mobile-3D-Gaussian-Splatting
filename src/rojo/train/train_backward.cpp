#include "train_backward.h"
#include "RojoShaders.h"

namespace msplat::rojo::train
{

rojoRHI::Result<TrainBackward> TrainBackward::Create(rojoRHI::Device &, const TrainBackwardOptions &)
{
	(void) rojoRHI::embedded::kTrainBackwardTileWaveLibrary;
	(void) rojoRHI::embedded::kTrainBackwardTilePortableLibrary;
	(void) rojoRHI::embedded::kTrainBackwardStepLibrary;
	return std::unexpected(rojoRHI::Error{rojoRHI::ErrorCategory::Unsupported, "TrainBackward::Create not yet implemented (Track 1)"});
}

void TrainBackward::Destroy(rojoRHI::Device &)
{}

void TrainBackward::Record(rojoRHI::Device &, rojoRHI::CommandList &, TrainBuffers &, const TrainCamera &,
                           const TrainStepParams &)
{}

}        // namespace msplat::rojo::train

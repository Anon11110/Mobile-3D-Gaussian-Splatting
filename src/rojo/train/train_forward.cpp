#include "train_forward.h"
#include "RojoShaders.h"
#include "compute_raster.h"

namespace msplat::rojo::train
{

rojoRHI::Result<TrainForward> TrainForward::Create(rojoRHI::Device &)
{
	// Verify isolated msplat-train RojoShaders.h & shared ComputeRaster::TileScheduleLibrary() symbols resolve cleanly.
	(void) rojoRHI::embedded::kTrainPreprocessLibrary;
	(void) rojoRHI::embedded::kTrainForwardTileLibrary;
	(void) ComputeRaster::TileScheduleLibrary();
	return std::unexpected(rojoRHI::Error{rojoRHI::ErrorCategory::Unsupported, "TrainForward::Create not yet implemented (Track 1)"});
}

void TrainForward::Destroy(rojoRHI::Device &)
{}

void TrainForward::Record(rojoRHI::Device &, rojoRHI::CommandList &, TrainBuffers &, const TrainCamera &,
                          const TrainForwardParams &)
{}

}        // namespace msplat::rojo::train

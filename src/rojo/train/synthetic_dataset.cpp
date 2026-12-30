#include "synthetic_dataset.h"
#include "RojoShaders.h"

namespace msplat::rojo::train
{

rojoRHI::Result<SyntheticDataset> SyntheticDataset::Create(rojoRHI::Device &, const engine::SplatSoA &,
                                                           const SyntheticDatasetConfig &)
{
	(void) rojoRHI::embedded::kTrainConvertGtLibrary;
	return std::unexpected(rojoRHI::Error{rojoRHI::ErrorCategory::Unsupported, "SyntheticDataset::Create not yet implemented (Track 3)"});
}

void SyntheticDataset::Destroy(rojoRHI::Device &)
{}

TrainDatasetView SyntheticDataset::AsDatasetView() const
{
	TrainDatasetView view{};
	view.trainViews   = m_trainViews;
	view.evalViews    = m_evalViews;
	view.gtMipBuffers = m_gtMipBuffers;
	view.mipWidths    = m_mipWidths;
	view.mipHeights   = m_mipHeights;
	view.sceneExtent  = m_sceneExtent;
	view.bgColor[0]   = m_bgColor[0];
	view.bgColor[1]   = m_bgColor[1];
	view.bgColor[2]   = m_bgColor[2];
	return view;
}

}        // namespace msplat::rojo::train

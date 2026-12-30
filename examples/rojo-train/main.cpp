#include "debug_failures.h"
#include "synthetic_dataset.h"
#include "trainer.h"
#include <iostream>
#include <string_view>

int main(int argc, char *argv[])
{
	msplat::test::disable_failure_dialogs();

	for (int i = 1; i < argc; ++i)
	{
		const std::string_view arg(argv[i]);
		if (arg == "--help" || arg == "-h")
		{
			std::cout << "Usage: rojo-train [--synthetic <scene.ply> | --colmap <dir>] "
			          << "[--steps N] [--width W] [--height H] [--export <out.ply>]\n";
			return 0;
		}
	}

	std::cout << "rojo-train (backend: " << MSPLAT_ROJO_BACKEND
	          << ") — Wave 0 CLI stub ready for Track 3 implementation.\n";
	return 0;
}

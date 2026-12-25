#pragma once

struct android_app;

namespace msplat::rojo::renderer
{

// The activity that the program runs for, set by android_main on the thread that runs main. Window takes the
// system's window from it. The command-line program has none, and its Window throws.
void SetAndroidApp(android_app *app);

// Runs what the next event of the activity's thread asks for, waiting up to `timeoutMs` for one, as long as it takes if
// that is -1. Returns false when there was none. The system waits for this thread to answer its calls into the
// activity, so a thread that is not busy with something short calls this.
bool ProcessAndroidEvent(int timeoutMs);

}        // namespace msplat::rojo::renderer

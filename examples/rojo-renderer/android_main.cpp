// The entry of the app: runs main.cpp's main, renamed, on the thread that android_native_app_glue starts for the
// NativeActivity. It is in the app only. The command-line program has a main of its own.

#include "window_android.h"

#include <android/log.h>
#include <android_native_app_glue.h>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <mutex>
#include <streambuf>
#include <string>
#include <system_error>

// The main of main.cpp, which the app's build renames, since a program may not call `main`.
int rendererMain(int argc, char **argv);

namespace
{

constexpr const char *kLogTag = "msplat";

// How long a thread that waits for another's main answers no event, at most, before it looks again.
constexpr int kLockPollMs = 50;

// Dear ImGui has one context per process, and the activity of an earlier android_main may still be in main when the
// next one starts. That activity is ending: android_apk.py makes the activity singleTask, so there is no second one
// beside a live one, such as a paused one that would keep this.
std::mutex g_main;

// Android discards standard output and error. The C++ streams get a buffer that writes each line to logcat, as it is
// written.
class LogcatBuffer : public std::streambuf
{
  public:
	explicit LogcatBuffer(int priority) :
	    m_priority(priority)
	{}

  protected:
	int_type overflow(int_type character) override
	{
		if (character != traits_type::eof())
		{
			std::lock_guard lock(m_mutex);
			if (character == '\n')
			{
				Write();
			}
			else
			{
				m_line += traits_type::to_char_type(character);
			}
		}
		return traits_type::not_eof(character);
	}

	// A line that was flushed before its end is written, rather than held back
	int sync() override
	{
		std::lock_guard lock(m_mutex);
		if (!m_line.empty())
		{
			Write();
		}
		return 0;
	}

  private:
	void Write()
	{
		__android_log_write(m_priority, kLogTag, m_line.c_str());
		m_line.clear();
	}

	int         m_priority;
	std::mutex  m_mutex;
	std::string m_line;
};

// The same for the C streams, which RojoRHI's own messages and libraries may use. Bionic lets a program replace them.
std::FILE *LogcatStream(int priority)
{
	std::FILE *stream = funopen(
	    reinterpret_cast<void *>(intptr_t(priority)),
	    nullptr,
	    [](void *cookie, const char *text, int size) {
		    __android_log_print(int(reinterpret_cast<intptr_t>(cookie)), kLogTag, "%.*s", size, text);
		    return size;
	    },
	    nullptr,
	    nullptr);
	std::setvbuf(stream, nullptr, _IOLBF, 4000);
	return stream;
}

// The scene files are relative paths, and an app does not choose its working directory. It is the folder that the
// system makes for the app's files, which the user can reach: the models are under assets/splats there.
void EnterExternalDirectory(const android_app &app)
{
	const char *path = app.activity->externalDataPath;
	if (path == nullptr)
	{
		std::cerr << "The app has no folder for its files on external storage" << std::endl;
		return;
	}
	std::error_code error;
	std::filesystem::current_path(path, error);
	if (error)
	{
		std::cerr << "Cannot enter " << path << ": " << error.message() << std::endl;
	}
}

}        // namespace

void android_main(android_app *app)
{
	// Once a process, which can outlive an activity and come here again
	[[maybe_unused]] static const bool redirected = [] {
		static LogcatBuffer out(ANDROID_LOG_INFO), error(ANDROID_LOG_ERROR);
		std::cout.rdbuf(&out);
		std::cerr.rdbuf(&error);
		stdout = LogcatStream(ANDROID_LOG_INFO);
		stderr = LogcatStream(ANDROID_LOG_ERROR);
		return true;
	}();

	// Android's main thread waits for this one in each call of the system into the activity: start, resume, a
	// window that comes or goes, destroy. So this thread answers events in every wait of its own, and none of them
	// is a wait for something that the main thread has to do first.
	//
	// The first window comes with the activity, and what is first waited for is the activity in the foreground with
	// its window, since loading a model takes seconds, during which no event is answered.
	while (!app->destroyRequested && (app->window == nullptr || app->activityState != APP_CMD_RESUME))
	{
		msplat::rojo::renderer::ProcessAndroidEvent(-1);
	}
	// Then the lock, which the thread of an earlier activity may still hold until its main ends. The system may be
	// waiting for this thread in the meantime, so it answers events between its tries.
	std::unique_lock lock(g_main, std::defer_lock);
	while (!app->destroyRequested && !lock.try_lock())
	{
		msplat::rojo::renderer::ProcessAndroidEvent(kLockPollMs);
	}
	if (lock.owns_lock())
	{
		EnterExternalDirectory(*app);
		msplat::rojo::renderer::SetAndroidApp(app);
		char      name[] = "msplat";
		char     *argv[] = {name, nullptr};
		const int result = rendererMain(1, argv);
		msplat::rojo::renderer::SetAndroidApp(nullptr);
		std::cout << "main returned " << result << std::endl;
		// Before the wait for the end, so that the next activity's thread does not wait for this one's end
		lock.unlock();
	}

	// Ends the activity and answers the system until it is destroyed, as it waits for this thread to do so.
	if (!app->destroyRequested)
	{
		ANativeActivity_finish(app->activity);
	}
	while (!app->destroyRequested)
	{
		msplat::rojo::renderer::ProcessAndroidEvent(-1);
	}
}

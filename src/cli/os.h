// What the command-line program asks of the operating system: os_win.cpp and os_linux.cpp.
#pragma once

#include <cstdio>
#include <filesystem>
#include <set>
#include <string>
#include <vector>

#include "srup.h"

namespace srup_cli {

// What follows the program's name, in UTF-8. On Windows this also has the console show UTF-8.
#ifdef _WIN32
std::vector<std::string> arguments(int argc, wchar_t** argv);
#else
std::vector<std::string> arguments(int argc, char** argv);
#endif

std::filesystem::path program_folder();

// Ctrl+C asks for this from now on. On Linux a second one ends the program.
void cancel_on_ctrl_c(srup_cancel* token);
// The same for the video command, and for the closing of the console: calls `stop`, on a thread of the system's or in a signal
// handler, so it may only store atomic values. It says whether there was something to stop. Null: no more.
void stop_on_ctrl_c(bool (*stop)());

// The lower-case extensions (".jpg") of the pictures the engine opens: the types a folder is scanned for.
std::set<std::wstring> decodable_extensions();

// The names in a folder, in natural order ("9.jpg" before "10.jpg"). Links to folders are left out. False: it cannot be read.
bool list_folder(const std::filesystem::path& dir, std::vector<std::wstring>& files, std::vector<std::wstring>& dirs);

// Whether two names mean the same file: on Windows without regard to case.
bool same_name(const std::wstring& a, const std::wstring& b);
// A path as a key for comparing paths: absolute, normalised, on Windows in lower case.
std::wstring path_key(const std::filesystem::path& p);

// Refuses an output that cannot be made (its name or path too long, its folder read-only or gone) before the picture is
// computed: makes the file and removes it again. A file that exists is left as it is; it must be one that can be replaced.
void probe_output(const std::filesystem::path& out);

std::FILE* create_text_file(const std::filesystem::path& p);  // null if it cannot be made

}  // namespace srup_cli

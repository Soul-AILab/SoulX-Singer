// Keep the GUI's main executable inside Contents/MacOS for Cocoa and Launch Services.
// Only the interpreter's private argv uses python3.10 (for sys.prefix and FX workers).
#include <mach-o/dyld.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern int Py_BytesMain(int argc, char **argv);

int main(int argc, char **argv) {
    char path[PATH_MAX], contents[PATH_MAX];
    uint32_t size = sizeof(path);
    if (_NSGetExecutablePath(path, &size) || !realpath(path, contents)) {
        fputs("Cannot locate Loxi Singer Studio executable\n", stderr);
        return 1;
    }
    // realpath returns an absolute path, independent of the launching directory.
    *strrchr(contents, '/') = '\0';
    char *macos = strrchr(contents, '/');
    if (!macos || strcmp(macos, "/MacOS") != 0) {
        fputs("Expected a Studio application bundle\n", stderr);
        return 1;
    }
    *macos = '\0';

    char **args = calloc((size_t)argc + 3, sizeof(*args));
    if (!args || asprintf(&args[0], "%s/Resources/python/bin/python3.10", contents) < 0 ||
        asprintf(&args[2], "%s/Resources/app.py", contents) < 0) {
        return 1;
    }
    args[1] = "-BEs";
    memcpy(args + 3, argv + 1, (size_t)(argc - 1) * sizeof(*args));
    unsetenv("__PYVENV_LAUNCHER__");
    return Py_BytesMain(argc + 2, args);
}

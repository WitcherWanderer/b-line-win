// Owns the launch-profile table both the program and this DLL read (on Linux one weak symbol serves both).
#include "xenithium/rt/card.hpp"
namespace xenithium::rt {
InstalledProfiles &installed_profiles() { static InstalledProfiles table; return table; }
}

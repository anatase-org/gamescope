#pragma once

namespace gamescope::Dmi
{
    // Missing DMI data is a non-match, including on systems without SMBIOS.
    bool ShouldDisableInternalPq( const char *pszDmiPath = "/sys/class/dmi/id" );
}

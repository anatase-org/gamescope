#include "Dmi.h"

#include <fstream>
#include <optional>
#include <string>

namespace gamescope::Dmi
{
    struct InternalPqQuirk
    {
        const char *pszSysVendor;
        const char *pszProductName;
        const char *pszBoardName;
    };

    // Match all specified fields exactly, like Linux DMI_EXACT_MATCH entries.
    // These panels advertise PQ in their EDID but need Gamma 2.2 output.
    static constexpr InternalPqQuirk s_InternalPqQuirks[] = {
        { "AYANEO",      "AYANEO 3",               nullptr },
        { "KONKR",       "KONKR FIT",              nullptr },
        { "ZOTAC",       nullptr,                  "G0A1W" },
        { "ZOTAC",       nullptr,                  "G1A1W" },
        { "ONE-NETBOOK", "ONEXPLAYER F1 OLED",     nullptr },
        { "ONE-NETBOOK", "ONEXPLAYER F1Pro",       nullptr },
        { "ONE-NETBOOK", "ONEXPLAYER F1 EVA-02",   nullptr },
    };

    static std::optional<std::string> ReadField( const char *pszDmiPath, const char *pszField )
    {
        std::ifstream file( std::string( pszDmiPath ) + "/" + pszField );
        std::string value;
        // getline removes the sysfs newline, preserving firmware spaces and case.
        if ( !std::getline( file, value ) || value.empty() )
            return std::nullopt;

        return value;
    }

    static bool MatchesField( const std::optional<std::string> &value, const char *pszExpected )
    {
        return !pszExpected || ( value && *value == pszExpected );
    }

    bool ShouldDisableInternalPq( const char *pszDmiPath )
    {
        const auto sysVendor = ReadField( pszDmiPath, "sys_vendor" );
        const auto productName = ReadField( pszDmiPath, "product_name" );
        const auto boardName = ReadField( pszDmiPath, "board_name" );

        for ( const auto &quirk : s_InternalPqQuirks )
        {
            if ( MatchesField( sysVendor, quirk.pszSysVendor ) &&
                 MatchesField( productName, quirk.pszProductName ) &&
                 MatchesField( boardName, quirk.pszBoardName ) )
                return true;
        }

        return false;
    }
}

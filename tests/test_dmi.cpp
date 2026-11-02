#include "Utils/Dmi.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

#include <unistd.h>

static void Require( bool bCondition, const char *pszMessage )
{
    if ( !bCondition )
    {
        std::fprintf( stderr, "%s\n", pszMessage );
        std::exit( 1 );
    }
}

class DmiFixture
{
public:
    DmiFixture()
    {
        char szTemplate[] = "dmi-test-XXXXXX";
        const char *pszPath = mkdtemp( szTemplate );
        Require( pszPath != nullptr, "Failed to create DMI fixture" );
        path = pszPath;
    }

    ~DmiFixture()
    {
        std::error_code error;
        std::filesystem::remove_all( path, error );
    }

    void SetField( const char *pszField, const char *pszValue )
    {
        const auto fieldPath = path / pszField;
        std::filesystem::remove_all( fieldPath );
        if ( !pszValue )
            return;

        std::ofstream file( fieldPath );
        file << pszValue;
        file.close();
        Require( bool( file ), "Failed to write DMI fixture" );
    }

    void Expect( bool bExpected ) const
    {
        Require( gamescope::Dmi::ShouldDisableInternalPq( path.c_str() ) == bExpected,
                 "Unexpected DMI quirk result" );
    }

    std::filesystem::path path;
};

int main()
{
    struct Device
    {
        const char *pszVendor;
        const char *pszField;
        const char *pszValue;
    };

    const Device affected[] = {
        { "AYANEO",      "product_name", "AYANEO 3" },
        { "KONKR",       "product_name", "KONKR FIT" },
        { "ZOTAC",       "board_name",   "G0A1W" },
        { "ZOTAC",       "board_name",   "G1A1W" },
        { "ONE-NETBOOK", "product_name", "ONEXPLAYER F1 OLED" },
        { "ONE-NETBOOK", "product_name", "ONEXPLAYER F1Pro" },
        { "ONE-NETBOOK", "product_name", "ONEXPLAYER F1 EVA-02" },
    };
    const char *unavailableValues[] = { nullptr, "", "\n", "Wrong value\n" };

    for ( const auto &device : affected )
    {
        DmiFixture fixture;
        fixture.SetField( "sys_vendor", device.pszVendor );
        fixture.SetField( device.pszField, device.pszValue );
        fixture.Expect( true ); // An unrelated DMI field may be absent.

        const std::string vendorLine = std::string( device.pszVendor ) + "\n";
        const std::string valueLine = std::string( device.pszValue ) + "\n";
        fixture.SetField( "sys_vendor", vendorLine.c_str() );
        fixture.SetField( device.pszField, valueLine.c_str() );
        fixture.Expect( true );

        for ( const char *pszVendor : unavailableValues )
        {
            fixture.SetField( "sys_vendor", pszVendor );
            fixture.Expect( false );
        }
        fixture.SetField( "sys_vendor", device.pszVendor );

        for ( const char *pszValue : unavailableValues )
        {
            fixture.SetField( device.pszField, pszValue );
            fixture.Expect( false );
        }
    }

    // Exact matches must preserve case and firmware spaces, with no prefix matching.
    const Device unaffected[] = {
        { "ONE-NETBOOK", "product_name", "ONEXPLAYER 3" },
        { "Valve",       "product_name", "Galileo" },
        { "Valve",       "product_name", "Jupiter" },
        { "ONE-NETBOOK", "product_name", "ONEXPLAYER F1" },
        { "ONE-NETBOOK", "product_name", "ONEXPLAYER F1L" },
        { "ONE-NETBOOK", "product_name", "ONEXPLAYER F1 EVA-01" },
        { "AYANEO",      "product_name", "AYANEO 3 Pro" },
        { "AYANEO",      "product_name", "AYANEO 30" },
        { "AYANEO",      "product_name", "ayaneo 3" },
        { "ayaneo",      "product_name", "AYANEO 3" },
        { "AYANEO ",     "product_name", "AYANEO 3" },
        { "AYANEO",      "product_name", " AYANEO 3" },
        { "AYANEO",      "product_name", "AYANEO 3 " },
        { "ZOTAC",       "board_name",   "G1A1W-01" },
        { "ZOTAC",       "product_name", "G0A1W" },
    };
    for ( const auto &device : unaffected )
    {
        DmiFixture fixture;
        fixture.SetField( "sys_vendor", device.pszVendor );
        fixture.SetField( device.pszField, device.pszValue );
        fixture.Expect( false );
    }

    DmiFixture fixture;
    fixture.Expect( false ); // Empty DMI directory.
    const auto missingPath = fixture.path / "missing";
    Require( !gamescope::Dmi::ShouldDisableInternalPq( missingPath.c_str() ),
             "Missing DMI directory must not match" );

    fixture.SetField( "product_name", "AYANEO 3\n" );
    // A symlink loop makes the field unreadable even when tests run as root.
    std::filesystem::create_symlink( "sys_vendor", fixture.path / "sys_vendor" );
    fixture.Expect( false );
    fixture.SetField( "sys_vendor", "AYANEO\n" );
    fixture.SetField( "product_name", nullptr );
    std::filesystem::create_directory( fixture.path / "product_name" );
    fixture.Expect( false ); // Opening or reading a field can fail.

    fixture.SetField( "product_name", "AYANEO 3\n" );
    if ( geteuid() != 0 )
    {
        std::filesystem::permissions( fixture.path / "sys_vendor", std::filesystem::perms::none );
        fixture.Expect( false );
    }

    return 0;
}

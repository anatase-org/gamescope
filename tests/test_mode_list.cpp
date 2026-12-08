#include <catch2/catch_test_macros.hpp>

#include "mode_list_file.h"

using namespace gamescope;

TEST_CASE("Mode list round-trip", "[mode_list]") {
	std::vector<BackendMode> modes = {
		{ 3840, 2160, 120 },
		{ 3840, 2160, 60 },
		{ 1920, 1080, 60 },
	};

	std::string text = EncodeModeList( modes );
	REQUIRE( text == "3840x2160@120\n3840x2160@60\n1920x1080@60\n" );

	std::vector<BackendMode> parsed = ParseModeList( text );
	REQUIRE( parsed.size() == 3 );
	for ( size_t i = 0; i < parsed.size(); i++ )
	{
		REQUIRE( parsed[i].uWidth == modes[i].uWidth );
		REQUIRE( parsed[i].uHeight == modes[i].uHeight );
		REQUIRE( parsed[i].uRefresh == modes[i].uRefresh );
	}
}

TEST_CASE("Mode list parse skips malformed lines", "[mode_list]") {
	std::string text = "1920x1080@60\ngarbage\n0x0@0\n1280x720@\n\n2560x1440@165\n";
	std::vector<BackendMode> parsed = ParseModeList( text );
	REQUIRE( parsed.size() == 2 );
	REQUIRE( parsed[0].uWidth == 1920 );
	REQUIRE( parsed[0].uHeight == 1080 );
	REQUIRE( parsed[0].uRefresh == 60 );
	REQUIRE( parsed[1].uWidth == 2560 );
	REQUIRE( parsed[1].uRefresh == 165 );
}

TEST_CASE("Mode list parse handles missing trailing newline", "[mode_list]") {
	std::vector<BackendMode> parsed = ParseModeList( "1920x1080@60" );
	REQUIRE( parsed.size() == 1 );
	REQUIRE( parsed[0].uRefresh == 60 );
}

TEST_CASE("Empty mode list encodes to empty text", "[mode_list]") {
	REQUIRE( EncodeModeList( {} ) == "" );
	REQUIRE( ParseModeList( "" ).empty() );
}

TEST_CASE("Mode list parse rejects out-of-range values", "[mode_list]") {
	std::string text = "-1x-1@-1\n20000x20000@60\n1920x1080@2000\n1920x1080@60\n";
	std::vector<BackendMode> parsed = ParseModeList( text );
	REQUIRE( parsed.size() == 1 );
	REQUIRE( parsed[0].uWidth == 1920 );
	REQUIRE( parsed[0].uHeight == 1080 );
	REQUIRE( parsed[0].uRefresh == 60 );
}

TEST_CASE("Display mode properties publish only changed values", "[mode_list]") {
	const std::vector<BackendMode> modes = {
		{ 3840, 2160, 144 },
		{ 1920, 1080, 60 },
	};
	auto external = MakeDisplayModePropertyState( true, modes );
	REQUIRE( external.modes == "3840x2160@144 1920x1080@60" );

	auto changes = GetDisplayModePropertyChanges( std::nullopt, external );
	REQUIRE( changes.modes );
	REQUIRE( changes.external );

	changes = GetDisplayModePropertyChanges( external, external );
	REQUIRE_FALSE( changes.modes );
	REQUIRE_FALSE( changes.external );

	auto changedModes = MakeDisplayModePropertyState( true, std::span{ modes }.first( 1 ) );
	changes = GetDisplayModePropertyChanges( external, changedModes );
	REQUIRE( changes.modes );
	REQUIRE_FALSE( changes.external );

	auto internal = MakeDisplayModePropertyState( false, modes );
	REQUIRE( internal.modes.empty() );
	changes = GetDisplayModePropertyChanges( std::nullopt, internal );
	REQUIRE( changes.modes );
	REQUIRE( changes.external );
	changes = GetDisplayModePropertyChanges( external, internal );
	REQUIRE( changes.modes );
	REQUIRE( changes.external );
	changes = GetDisplayModePropertyChanges( internal, internal );
	REQUIRE_FALSE( changes.modes );
	REQUIRE_FALSE( changes.external );
	changes = GetDisplayModePropertyChanges( internal, external );
	REQUIRE( changes.modes );
	REQUIRE( changes.external );
}

TEST_CASE("Display mode property truncation preserves complete modes", "[mode_list]") {
	const std::vector<BackendMode> modes( 1000, { 3840, 2160, 144 } );
	const auto state = MakeDisplayModePropertyState( true, modes );
	REQUIRE( state.modes.size() <= 4095 );
	REQUIRE( state.modes.ends_with( "3840x2160@144" ) );
	REQUIRE( state.modes.size() == ( sizeof( "3840x2160@144 " ) - 1 ) * 292 - 1 );
}

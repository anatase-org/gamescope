#pragma once

#include "gamescope_shared.h"

#include <cstdio>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace gamescope
{
    // Sidecar text format: one "WxH@R" per line, connector preference order.
    inline std::string EncodeModeList( std::span<const BackendMode> modes )
    {
        std::string sText;
        for ( const BackendMode &mode : modes )
        {
            char szLine[64];
            snprintf( szLine, sizeof( szLine ), "%ux%u@%u\n", mode.uWidth, mode.uHeight, mode.uRefresh );
            sText += szLine;
        }
        return sText;
    }

    inline std::vector<BackendMode> ParseModeList( std::string_view text )
    {
        std::vector<BackendMode> modes;
        size_t ulPos = 0;
        while ( ulPos < text.size() )
        {
            size_t ulEnd = text.find( '\n', ulPos );
            if ( ulEnd == std::string_view::npos )
                ulEnd = text.size();

            std::string line{ text.substr( ulPos, ulEnd - ulPos ) };
            ulPos = ulEnd + 1;

            BackendMode mode{};
            if ( sscanf( line.c_str(), "%ux%u@%u", &mode.uWidth, &mode.uHeight, &mode.uRefresh ) != 3 )
                continue;
            if ( !mode.uWidth || !mode.uHeight || !mode.uRefresh )
                continue;
            // Catches "%u" swallowing negatives as huge values, and other garbage.
            if ( mode.uWidth > 16384 || mode.uHeight > 16384 || mode.uRefresh > 1000 )
                continue;

            modes.push_back( mode );
        }
        return modes;
    }

    // Steam treats property writes as display-change events, even if the
    // values haven't changed. Compare the two properties independently.
    struct DisplayModePropertyState
    {
        bool external = false;
        std::string modes;
    };

    struct DisplayModePropertyChanges
    {
        bool modes;
        bool external;
    };

    inline DisplayModePropertyChanges GetDisplayModePropertyChanges(
        const std::optional<DisplayModePropertyState> &previous,
        const DisplayModePropertyState &next )
    {
        return {
            .modes = !previous || previous->external != next.external || previous->modes != next.modes,
            .external = !previous || previous->external != next.external,
        };
    }

    inline DisplayModePropertyState MakeDisplayModePropertyState(
        bool external, std::span<const BackendMode> modes )
    {
        DisplayModePropertyState state{ .external = external, .modes = {} };
        if ( !external )
            return state;

        // The X11 property historically uses a space-separated mode list,
        // capped at 4095 bytes. Never publish a partially truncated mode.
        for ( const BackendMode &mode : modes )
        {
            char token[64];
            int len = snprintf( token, sizeof( token ), "%s%ux%u@%u",
                state.modes.empty() ? "" : " ", mode.uWidth, mode.uHeight, mode.uRefresh );
            if ( len < 0 || size_t( len ) >= sizeof( token ) || state.modes.size() + size_t( len ) > 4095 )
                break;
            state.modes.append( token, len );
        }
        return state;
    }

    void WriteModeListFile( std::span<const BackendMode> modes );
    std::vector<BackendMode> LoadModeListFile();
}

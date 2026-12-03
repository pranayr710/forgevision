# FindPylon.cmake
# ---------------
# Finds the Basler Pylon SDK (supports Pylon 5, 6, 7+ on Linux).
#
# First tries the official pylon CMake config file shipped with modern installs.
# Falls back to a manual search if that is not present.
#
# Imported target created:
# Pylon::pylon
#
# Variables set (legacy, prefer the imported target):
# Pylon_FOUND
# Pylon_INCLUDE_DIRS
# Pylon_LIBRARIES
# Pylon_VERSION

# Honour PYLON_ROOT (CMake variable or environment variable), then the
# installer's default prefixes. The SDK is never vendored into this repo:
# install it from Basler and point PYLON_ROOT at it (drivers/README.md).
set ( _PYLON_SEARCH_ROOTS
    "${PYLON_ROOT}"
    "$ENV{PYLON_ROOT}"
    /opt/pylon
    /opt/pylon5
    /opt/pylon6
    /opt/pylon7
    /usr/local
    /usr
)

# ---- 1. Try the official CMake config first ----------------------------------
find_package ( pylon CONFIG QUIET
    HINTS
    "${PYLON_ROOT}/lib/cmake/pylon"
    "$ENV{PYLON_ROOT}/lib/cmake/pylon"
    /opt/pylon/lib/cmake/pylon
    /opt/pylon5/lib/cmake/pylon
    /opt/pylon6/lib/cmake/pylon
    /opt/pylon7/lib/cmake/pylon
)

if ( pylon_FOUND )
    # Wrap pylon::pylon under our canonical Pylon::pylon alias if needed
    if ( NOT TARGET Pylon::pylon )
        add_library ( Pylon::pylon ALIAS pylon::pylon )
    endif ()

    set ( Pylon_FOUND TRUE )
    set ( Pylon_VERSION "${pylon_VERSION}" )

    # Extract include dirs & libs from the imported target for legacy users
    get_target_property ( Pylon_INCLUDE_DIRS pylon::pylon INTERFACE_INCLUDE_DIRECTORIES )
    set ( Pylon_LIBRARIES pylon::pylon )
    message ( STATUS "Found Pylon (config): ${Pylon_VERSION}" )
    return ()
endif ()

# ---- 2. Manual search -------------------------------------------------------

# -- Headers ------------------------------------------------------------------
find_path ( Pylon_INCLUDE_DIR
    NAMES pylon/PylonIncludes.h
    HINTS ${_PYLON_SEARCH_ROOTS}
    PATH_SUFFIXES include
    DOC "Pylon SDK include directory"
)

# -- Version ------------------------------------------------------------------
if ( Pylon_INCLUDE_DIR AND EXISTS "${Pylon_INCLUDE_DIR}/pylon/PylonVersionNumber.h" )
    file ( READ "${Pylon_INCLUDE_DIR}/pylon/PylonVersionNumber.h" _pylon_ver_file )

    string ( REGEX MATCH "#define PYLON_VERSION_MAJOR[ \t]+([0-9]+)" _ "${_pylon_ver_file}" )
    set ( _pylon_major "${CMAKE_MATCH_1}" )
    string ( REGEX MATCH "#define PYLON_VERSION_MINOR[ \t]+([0-9]+)" _ "${_pylon_ver_file}" )
    set ( _pylon_minor "${CMAKE_MATCH_1}" )
    string ( REGEX MATCH "#define PYLON_VERSION_SUBMINOR[ \t]+([0-9]+)" _ "${_pylon_ver_file}" )
    set ( _pylon_patch "${CMAKE_MATCH_1}" )

    set ( Pylon_VERSION "${_pylon_major}.${_pylon_minor}.${_pylon_patch}" )
endif ()

# -- Libraries ----------------------------------------------------------------
# Pylon 5 uses individual libraries; Pylon 6/7 ships a single libpylon_universal.so
find_library ( Pylon_LIBRARY_UNIVERSAL
    NAMES pylon pylon_universal pylonbase
    HINTS ${_PYLON_SEARCH_ROOTS}
    PATH_SUFFIXES lib/x64 lib lib64
    DOC "Pylon universal/base library"
)

set ( Pylon_LIBRARIES "" )

if ( Pylon_LIBRARY_UNIVERSAL )
    list ( APPEND Pylon_LIBRARIES "${Pylon_LIBRARY_UNIVERSAL}" )
else ()
    # Pylon 5 component libraries
    foreach ( _lib IN ITEMS
        pylonbase
        pylonutility
        GCBase_gcc_v3_1_Basler_pylon
        GenApi_gcc_v3_1_Basler_pylon
        Log_gcc_v3_1_Basler_pylon
        log4cpp_gcc_v3_1_Basler_pylon
        MathParser_gcc_v3_1_Basler_pylon
        NodeMapData_gcc_v3_1_Basler_pylon
        XmlParser_gcc_v3_1_Basler_pylon
    )
        find_library ( _pylon_${_lib}
            NAMES "${_lib}"
            HINTS ${_PYLON_SEARCH_ROOTS}
            PATH_SUFFIXES
                "lib/${_PYLON_ARCH}"
                lib
                lib64
        )

        if ( _pylon_${_lib} )
            list ( APPEND Pylon_LIBRARIES "${_pylon_${_lib}}" )
        endif ()

        unset ( _pylon_${_lib} CACHE )
    endforeach ()
endif ()

# The RPATH / runpath set by Pylon headers expects the lib dir on LD_LIBRARY_PATH
if ( Pylon_LIBRARY_UNIVERSAL )
    get_filename_component ( Pylon_LIBRARY_DIR "${Pylon_LIBRARY_UNIVERSAL}" DIRECTORY )
endif ()

# ---- Create imported target -------------------------------------------------
include ( FindPackageHandleStandardArgs )
find_package_handle_standard_args ( Pylon
    REQUIRED_VARS Pylon_INCLUDE_DIR Pylon_LIBRARIES
    VERSION_VAR Pylon_VERSION
)

if ( Pylon_FOUND AND NOT TARGET Pylon::pylon )
    add_library ( Pylon::pylon INTERFACE IMPORTED )
    set_target_properties ( Pylon::pylon PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES "${Pylon_INCLUDE_DIR}"
        INTERFACE_LINK_LIBRARIES "${Pylon_LIBRARIES}"
        INTERFACE_LINK_DIRECTORIES "${Pylon_LIBRARY_DIR}"
    )

    # On Linux the Pylon libs need to be found at runtime.
    # Add the lib directory as an RPATH contribution.
    if ( Pylon_LIBRARY_DIR )
        set_property ( TARGET Pylon::pylon APPEND PROPERTY
            INTERFACE_LINK_OPTIONS "-Wl,-rpath,${Pylon_LIBRARY_DIR}" )
    endif ()
endif ()

set ( Pylon_INCLUDE_DIRS "${Pylon_INCLUDE_DIR}" )

mark_as_advanced ( Pylon_INCLUDE_DIR Pylon_LIBRARY_UNIVERSAL )

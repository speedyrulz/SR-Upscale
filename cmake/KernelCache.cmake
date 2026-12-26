# Prebuilt kernel cache: the object files of the slow CUDA kernel libraries (srup_ck_int8, srup_ck_convrot_fast,
# srup_w8a8_gelu, srup_flash2, srup_gemm, srup_mea), kept in a folder outside the repository and reused by any build whose
# inputs are the same.
#
# Off unless SRUP_KERNEL_CACHE_DIR names a folder (the CMake variable, or the environment variable of that name at the
# first configure). Off, srup_link_kernel_objects() links $<TARGET_OBJECTS:lib> into the engine exactly as before.
#
# On, each library gets a key: the SHA-256 of a text naming the submodule commits, the CUDA and MSVC compiler versions,
# the CUDA architectures, the build type, the compile options, definitions and include folders of the library and of
# its folder, the CMake compiler flags, and the contents of the library's own sources and of every header from this
# repository (outside third_party) they include, followed through quoted #include lines. A folder <cache>/<lib>-<key>
# holding the objects is a hit: they are copied into the build folder and linked, and the library is not compiled.
# A miss compiles the library as usual and a build step copies its objects into the cache afterwards.
#
# Any submodule with uncommitted changes to tracked files, or a source tree that is not a git checkout, turns the
# cache off for the whole configure (with a message), since the key names the submodules by commit only. The files
# from this repository that went into a key are configure dependencies, so editing one reruns CMake, which computes a
# new key. Edits inside third_party made after the configure are not seen: reconfigure after changing a submodule.

set(SRUP_KERNEL_CACHE_DIR "$ENV{SRUP_KERNEL_CACHE_DIR}" CACHE PATH
    "Folder of prebuilt CUDA kernel objects, outside the repository; empty for none")

set(_srup_kc_schema "srup-kernel-cache 1")
set(_srup_kc_enabled OFF)

if(SRUP_KERNEL_CACHE_DIR)
    file(TO_CMAKE_PATH "${SRUP_KERNEL_CACHE_DIR}" _srup_kc_dir)
    get_filename_component(_srup_kc_dir "${_srup_kc_dir}" ABSOLUTE)
    string(TOLOWER "${_srup_kc_dir}/" _kc_lower)
    string(TOLOWER "${CMAKE_SOURCE_DIR}/" _src_lower)
    string(FIND "${_kc_lower}" "${_src_lower}" _kc_inside)
    if(_kc_inside EQUAL 0)
        message(FATAL_ERROR "SRUP_KERNEL_CACHE_DIR (${_srup_kc_dir}) is inside the source tree; give a folder outside it")
    endif()
    if(SRUP_RELEASE_DIR)
        file(TO_CMAKE_PATH "${SRUP_RELEASE_DIR}" _rel)
        string(TOLOWER "${_rel}/" _rel_lower)
        string(FIND "${_kc_lower}" "${_rel_lower}" _kc_in_release)
        if(_kc_in_release EQUAL 0)
            message(FATAL_ERROR "SRUP_KERNEL_CACHE_DIR (${_srup_kc_dir}) is inside SRUP_RELEASE_DIR")
        endif()
    endif()

    find_package(Git QUIET)
    set(_srup_kc_enabled ON)
    set(_srup_kc_global "${_srup_kc_schema}\n")
    if(NOT GIT_EXECUTABLE)
        message(STATUS "Kernel cache: off (git not found)")
        set(_srup_kc_enabled OFF)
    endif()
    # The submodules every kernel library reads from, by commit; a submodule with local changes turns the cache off.
    foreach(_sub IN ITEMS comfy-kitchen cutlass flash-attention)
        if(NOT _srup_kc_enabled)
            break()
        endif()
        set(_subdir "${SRUP_THIRD_PARTY}/${_sub}")
        execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${_subdir}" rev-parse HEAD
            OUTPUT_VARIABLE _commit RESULT_VARIABLE _rc OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
        execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${_subdir}" status --porcelain --untracked-files=no
            OUTPUT_VARIABLE _dirty RESULT_VARIABLE _rc2 OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
        if(NOT _rc EQUAL 0 OR NOT _rc2 EQUAL 0 OR NOT _commit)
            message(STATUS "Kernel cache: off (third_party/${_sub} is not a git checkout)")
            set(_srup_kc_enabled OFF)
        elseif(_dirty)
            message(STATUS "Kernel cache: off (third_party/${_sub} has local changes)")
            set(_srup_kc_enabled OFF)
        else()
            string(APPEND _srup_kc_global "submodule ${_sub} ${_commit}\n")
            # a checkout of another commit rewrites the submodule's HEAD, which reruns CMake
            execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${_subdir}" rev-parse --absolute-git-dir
                OUTPUT_VARIABLE _gitdir OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
            if(_gitdir AND EXISTS "${_gitdir}/HEAD")
                set_property(DIRECTORY "${CMAKE_SOURCE_DIR}" APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_gitdir}/HEAD")
            endif()
        endif()
    endforeach()

    if(_srup_kc_enabled)
        if(CMAKE_CONFIGURATION_TYPES)
            message(STATUS "Kernel cache: off (multi-configuration generator)")
            set(_srup_kc_enabled OFF)
        endif()
    endif()

    if(_srup_kc_enabled)
        string(TOUPPER "${CMAKE_BUILD_TYPE}" _cfg)
        string(APPEND _srup_kc_global
            "cmake ${CMAKE_MAJOR_VERSION}.${CMAKE_MINOR_VERSION} ${CMAKE_GENERATOR}\n"
            "cuda ${CMAKE_CUDA_COMPILER_ID} ${CMAKE_CUDA_COMPILER_VERSION}\n"
            "host ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION} ${CMAKE_CUDA_HOST_COMPILER}\n"
            "build_type ${CMAKE_BUILD_TYPE}\n"
            "CMAKE_CUDA_FLAGS ${CMAKE_CUDA_FLAGS}\n"
            "CMAKE_CUDA_FLAGS_${_cfg} ${CMAKE_CUDA_FLAGS_${_cfg}}\n"
            "CMAKE_CUDA_STANDARD ${CMAKE_CUDA_STANDARD} ${CMAKE_CUDA_STANDARD_REQUIRED} ${CMAKE_CUDA_EXTENSIONS}\n"
            "CMAKE_MSVC_RUNTIME_LIBRARY ${CMAKE_MSVC_RUNTIME_LIBRARY}\n"
            "CMAKE_CUDA_RUNTIME_LIBRARY ${CMAKE_CUDA_RUNTIME_LIBRARY}\n")
        file(MAKE_DIRECTORY "${_srup_kc_dir}")
        message(STATUS "Kernel cache: ${_srup_kc_dir}")
        # the cache entries this build folder uses, for pruning a cache folder (one name per line)
        file(WRITE "${CMAKE_BINARY_DIR}/kernel-cache-entries.txt" "")
    endif()
endif()

# Replaces the source folder by a placeholder, so that a key does not depend on where the checkout is.
function(_srup_kc_relative out text)
    string(REPLACE "${CMAKE_SOURCE_DIR}" "<src>" text "${text}")
    set(${out} "${text}" PARENT_SCOPE)
endfunction()

# True when path is inside this repository but not under third_party.
function(_srup_kc_own_file out path)
    string(TOLOWER "${path}" _p)
    string(TOLOWER "${CMAKE_SOURCE_DIR}/" _src)
    string(TOLOWER "${SRUP_THIRD_PARTY}/" _tp)
    string(FIND "${_p}" "${_src}" _in_src)
    string(FIND "${_p}" "${_tp}" _in_tp)
    if(_in_src EQUAL 0 AND NOT _in_tp EQUAL 0)
        set(${out} TRUE PARENT_SCOPE)
    else()
        set(${out} FALSE PARENT_SCOPE)
    endif()
endfunction()

# The library's sources and the repository's own headers they include (quoted #include lines, resolved against the
# including file's folder and then the library's include folders), followed recursively through own files only.
function(_srup_kc_own_inputs out lib)
    get_target_property(_srcdir ${lib} SOURCE_DIR)
    get_target_property(_sources ${lib} SOURCES)
    get_target_property(_incs ${lib} INCLUDE_DIRECTORIES)
    if(NOT _incs)
        set(_incs "")
    endif()
    set(_queue "")
    foreach(_s IN LISTS _sources)
        get_filename_component(_s "${_s}" ABSOLUTE BASE_DIR "${_srcdir}")
        list(APPEND _queue "${_s}")
    endforeach()
    set(_seen "")
    set(_own "")
    while(_queue)
        list(POP_FRONT _queue _f)
        if("${_f}" IN_LIST _seen)
            continue()
        endif()
        list(APPEND _seen "${_f}")
        _srup_kc_own_file(_is_own "${_f}")
        if(_is_own)
            list(APPEND _own "${_f}")
        endif()
        file(STRINGS "${_f}" _lines REGEX "^[ \t]*#[ \t]*include[ \t]*\"")
        get_filename_component(_fdir "${_f}" DIRECTORY)
        foreach(_l IN LISTS _lines)
            string(REGEX REPLACE "^[ \t]*#[ \t]*include[ \t]*\"([^\"]+)\".*" "\\1" _name "${_l}")
            foreach(_d IN ITEMS "${_fdir}" ${_incs})
                if(EXISTS "${_d}/${_name}" AND NOT IS_DIRECTORY "${_d}/${_name}")
                    get_filename_component(_hit "${_d}/${_name}" ABSOLUTE)
                    _srup_kc_own_file(_hit_own "${_hit}")
                    # third-party headers are covered by the submodule commits; only own files are followed
                    if(_hit_own)
                        list(APPEND _queue "${_hit}")
                    endif()
                    break()
                endif()
            endforeach()
        endforeach()
    endwhile()
    list(SORT _own)
    set(${out} "${_own}" PARENT_SCOPE)
endfunction()

# Links the objects of OBJECT library lib into consumer: compiled here, or taken from the kernel cache on a hit.
function(srup_link_kernel_objects lib consumer)
    if(NOT _srup_kc_enabled)
        target_sources(${consumer} PRIVATE $<TARGET_OBJECTS:${lib}>)
        return()
    endif()

    set(_key "${_srup_kc_global}library ${lib}\n")
    get_target_property(_srcdir ${lib} SOURCE_DIR)
    foreach(_prop IN ITEMS SOURCES COMPILE_OPTIONS COMPILE_DEFINITIONS INCLUDE_DIRECTORIES CUDA_ARCHITECTURES
                         CUDA_STANDARD CUDA_SEPARABLE_COMPILATION CUDA_RUNTIME_LIBRARY MSVC_RUNTIME_LIBRARY
                         POSITION_INDEPENDENT_CODE)
        get_target_property(_v ${lib} ${_prop})
        if(_v MATCHES "-NOTFOUND$")
            set(_v "")
        endif()
        if(_prop STREQUAL "CUDA_ARCHITECTURES" AND _v STREQUAL "native")
            set(_v "native=${CMAKE_CUDA_ARCHITECTURES_NATIVE}")
        endif()
        string(APPEND _key "target ${_prop} ${_v}\n")
    endforeach()
    foreach(_prop IN ITEMS COMPILE_OPTIONS COMPILE_DEFINITIONS INCLUDE_DIRECTORIES)
        get_directory_property(_v DIRECTORY "${_srcdir}" ${_prop})
        string(APPEND _key "directory ${_prop} ${_v}\n")
    endforeach()
    _srup_kc_own_inputs(_own ${lib})
    foreach(_f IN LISTS _own)
        # line endings folded, so that checkouts with and without core.autocrlf share entries
        file(READ "${_f}" _text)
        string(REPLACE "\r\n" "\n" _text "${_text}")
        string(SHA256 _h "${_text}")
        string(APPEND _key "file ${_f} ${_h}\n")
    endforeach()
    set_property(DIRECTORY "${CMAKE_SOURCE_DIR}" APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_own})
    _srup_kc_relative(_key "${_key}")
    string(SHA256 _hash "${_key}")
    string(SUBSTRING "${_hash}" 0 20 _hash)
    set(_entry_name "${lib}-${_hash}")
    set(_entry "${_srup_kc_dir}/${_entry_name}")
    file(APPEND "${CMAKE_BINARY_DIR}/kernel-cache-entries.txt" "${_entry_name}\n")

    set(_objects "")
    if(EXISTS "${_entry}/objects.txt")
        file(STRINGS "${_entry}/objects.txt" _names)
        set(_complete TRUE)
        foreach(_n IN LISTS _names)
            if(NOT EXISTS "${_entry}/${_n}")
                set(_complete FALSE)
            endif()
        endforeach()
        if(_complete AND _names)
            # a folder per key: the copies keep the cached files' times, so only a new path makes Ninja link again
            file(REMOVE_RECURSE "${CMAKE_BINARY_DIR}/kernel-cache/${lib}")
            set(_local "${CMAKE_BINARY_DIR}/kernel-cache/${lib}/${_hash}")
            file(MAKE_DIRECTORY "${_local}")
            foreach(_n IN LISTS _names)
                file(COPY "${_entry}/${_n}" DESTINATION "${_local}")
                list(APPEND _objects "${_local}/${_n}")
            endforeach()
        endif()
    endif()

    if(_objects)
        message(STATUS "Kernel cache: ${lib} from ${_entry_name}")
        # not compiled: nothing depends on the library's objects any more, and it is left out of "all"
        set_target_properties(${lib} PROPERTIES EXCLUDE_FROM_ALL ON)
        set_source_files_properties(${_objects} PROPERTIES EXTERNAL_OBJECT ON)
        target_sources(${consumer} PRIVATE ${_objects})
    else()
        message(STATUS "Kernel cache: ${lib} compiled, then stored as ${_entry_name}")
        target_sources(${consumer} PRIVATE $<TARGET_OBJECTS:${lib}>)
        file(WRITE "${CMAKE_BINARY_DIR}/kernel-cache-keys/${_entry_name}.txt" "${_key}")
        add_custom_target(${lib}_cache_store ALL
            COMMAND "${CMAKE_COMMAND}" "-DENTRY=${_entry}"
                    "-DKEY_FILE=${CMAKE_BINARY_DIR}/kernel-cache-keys/${_entry_name}.txt"
                    "-DOBJECTS=$<JOIN:$<TARGET_OBJECTS:${lib}>,|>"
                    -P "${CMAKE_SOURCE_DIR}/cmake/KernelCacheStore.cmake"
            COMMENT "Storing ${lib} in the kernel cache"
            VERBATIM)
        add_dependencies(${lib}_cache_store ${lib})
    endif()
endfunction()

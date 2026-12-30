# The worker's tests: the harness of tests/unit, no GPU, no network.
file(GLOB SRUP_WORKER_TEST_FILES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/test_*.cpp)
add_executable(srup_worker_tests ${SRUP_ROOT}/tests/unit/main.cpp ${SRUP_WORKER_TEST_FILES})
target_include_directories(srup_worker_tests PRIVATE ${SRUP_ROOT}/tests/unit)
target_link_libraries(srup_worker_tests PRIVATE srup_worker_core webp srup_jpeg)
target_compile_definitions(srup_worker_tests PRIVATE
    SRUP_DOWNLOADER_CPP="${SRUP_ROOT}/src/app/Downloader.cpp" SRUP_WORKER_PROGRAM="$<TARGET_FILE:srup-worker>")
target_compile_options(srup_worker_tests PRIVATE ${SRUP_WORKER_FLAGS})
add_dependencies(srup_worker_tests srup-worker)
if(TARGET srup_engine)
    target_sources(srup_worker_tests PRIVATE engine_test.cpp ../engine_backend.cpp)
    target_link_libraries(srup_worker_tests PRIVATE srup_engine)
    set_target_properties(srup_worker_tests PROPERTIES LINKER_LANGUAGE CXX)
endif()
add_test(NAME srup_worker_tests COMMAND srup_worker_tests)

# The application's side (src/app/RemoteSession.h): its own tests, and against this worker's code. And a whole run on a
# rented machine (src/app/RemoteRun.h), all made up, the window's decisions about it (src/app/RemotePlan.h), the
# application's own stand-in for vast.ai (src/app/RemoteFake.h), and the record of a run (src/app/RunRecord.h).
add_executable(srup_remote_tests ${SRUP_ROOT}/tests/unit/main.cpp remote_test.cpp
    ${SRUP_ROOT}/tests/unit/test_cpu_remotesession.cpp ${SRUP_ROOT}/tests/unit/test_cpu_remoterun.cpp
    ${SRUP_ROOT}/tests/unit/test_cpu_remoteplan.cpp ${SRUP_ROOT}/src/app/RemotePlan.cpp
    ${SRUP_ROOT}/tests/unit/test_cpu_remotefake.cpp ${SRUP_ROOT}/src/app/RemoteFake.cpp
    ${SRUP_ROOT}/tests/unit/test_cpu_runrecord.cpp ${SRUP_ROOT}/src/app/RunRecord.cpp
    ${SRUP_ROOT}/src/app/RemoteRun.cpp ${SRUP_ROOT}/src/app/RemoteSession.cpp ${SRUP_ROOT}/src/app/Vast.cpp ${SRUP_ROOT}/src/engine/json.cpp
    ${SRUP_ROOT}/src/engine/area_plan.cpp
    ${SRUP_ROOT}/src/app/TouchRules.cpp ${SRUP_ROOT}/src/app/TouchPanel.cpp) # what a rented photo locks; Settings.h needs the panel's
target_include_directories(srup_remote_tests PRIVATE ${SRUP_ROOT}/tests/unit)
target_link_libraries(srup_remote_tests PRIVATE srup_worker_core)
target_compile_definitions(srup_remote_tests PRIVATE SRUP_RESOURCES_RESW="${SRUP_ROOT}/src/app/Strings/en-US/Resources.resw")
target_compile_options(srup_remote_tests PRIVATE ${SRUP_WORKER_FLAGS})
add_test(NAME srup_remote_session COMMAND srup_remote_tests session_)
add_test(NAME srup_remote_worker COMMAND srup_remote_tests remote_)
add_test(NAME srup_remote_run COMMAND srup_remote_tests run_)
add_test(NAME srup_remote_plan COMMAND srup_remote_tests plan_)
add_test(NAME srup_remote_fake COMMAND srup_remote_tests fake_)
add_test(NAME srup_remote_record COMMAND srup_remote_tests record_)

# Linux only: a small program that links the static engine and checks it (smoke.cpp).
add_executable(srup_smoke smoke.cpp)
target_link_libraries(srup_smoke PRIVATE srup_engine)
target_compile_options(srup_smoke PRIVATE -Wall -Wextra -ffp-contract=off)
set_target_properties(srup_smoke PROPERTIES LINKER_LANGUAGE CXX)

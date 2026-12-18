add_executable(thesis_tests test.cpp test_models.cpp test_leaf.cpp)

target_link_libraries(thesis_tests PRIVATE 
    learned_index_lib 
    GTest::gtest_main
)

# Automatically find and register all the TEST() macros you write
include(GoogleTest)
gtest_discover_tests(thesis_tests)

add_executable(rmi_builder_tests test_builder.cpp)
target_link_libraries(rmi_builder_tests PRIVATE
    learned_index_lib
    GTest::gtest_main
)
gtest_discover_tests(rmi_builder_tests)

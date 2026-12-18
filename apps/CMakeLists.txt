add_library(experiment_config STATIC
    experiments_config/experiment_config.cpp
)
target_include_directories(experiment_config PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
)
target_link_libraries(experiment_config PUBLIC learned_index_lib)

add_executable(workload_experiment workload_experiment.cpp)
target_include_directories(workload_experiment PUBLIC ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(workload_experiment PRIVATE experiment_config learned_index_lib matplot)

add_executable(retrain_experiment retrain_experiment.cpp)
target_include_directories(retrain_experiment PUBLIC ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(retrain_experiment PRIVATE experiment_config learned_index_lib matplot)

add_executable(search_experiments
    search_experiments/search_experiments.cpp
)
target_include_directories(search_experiments PUBLIC ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(search_experiments PRIVATE learned_index_lib matplot 
    experiment_config
)

add_executable(build_times
    builds_experiments/build_times.cpp
)
target_link_libraries(build_times PRIVATE learned_index_lib matplot 
    experiment_config
)

add_executable(insert_tests
    insert_tests.cpp
)
target_link_libraries(insert_tests PRIVATE learned_index_lib experiment_config)

add_executable(mutation_experiment
    search_experiments/mutation_experiment.cpp
)
target_include_directories(mutation_experiment PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/structure_experiments
)
target_link_libraries(mutation_experiment PRIVATE learned_index_lib 
    experiment_config
)

add_executable(sequence_insert_comparison
    search_experiments/sequence_insert_comparison.cpp
)
target_include_directories(sequence_insert_comparison PRIVATE
    ${CMAKE_SOURCE_DIR}/third_party/ALEX/src/core
)
target_compile_options(sequence_insert_comparison PRIVATE
    -mpopcnt -mlzcnt -mbmi
)
target_link_libraries(sequence_insert_comparison PRIVATE learned_index_lib matplot
    experiment_config
)

add_executable(rmi_structure_experiment
    structure_experiments/rmi_structure_runner.cpp
)
target_link_libraries(rmi_structure_experiment PRIVATE learned_index_lib)
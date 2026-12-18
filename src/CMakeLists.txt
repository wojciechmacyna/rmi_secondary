add_library(learned_index_lib STATIC 
model.cpp
leaf.cpp
buffer.cpp
RMITree.cpp
scheduler.cpp
costEstimator.cpp
RMIBuilder.cpp
)


# Tell the library where to find its header files, and make sure anyone 
# who links this library ALSO gets access to these headers (PUBLIC)
target_include_directories(learned_index_lib PUBLIC ${CMAKE_SOURCE_DIR}/include)

target_link_libraries(learned_index_lib PUBLIC 
    "${TORCH_LIBRARIES}"
    dlib::dlib
    tlx
    armadillo
)
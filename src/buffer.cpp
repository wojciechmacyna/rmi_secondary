#include "rmi/buffer.hpp"

void MapBuffer::put(key_type key, position_type position, EntryState state)
{
    data_[{key, position}] = state;
}

void MapBuffer::remove(key_type key, position_type position)
{
    data_.erase({key, position});
}

void MapBuffer::clear()
{
    data_.clear();
}

std::vector<BufferSearch> MapBuffer::search(key_type key) const
{
    std::vector<BufferSearch> out;
    auto it = data_.lower_bound({key, std::numeric_limits<position_type>::min()});
    for (; it != data_.end() && it->first.first == key; ++it)
        out.push_back({it->first.second, it->second});
    return out;
}

std::vector<BufferEntry> MapBuffer::get_data()
{
    std::vector<BufferEntry> result;
    result.reserve(data_.size());
    for (const auto &[kp, state] : data_)
    {
        result.push_back({kp.first, kp.second, state});
    }
    return result;
}

void BPTreeBuffer::put(key_type key, position_type position, EntryState state)
{
    map_[{key, position}] = state;
}

void BPTreeBuffer::remove(key_type key, position_type position)
{
    map_.erase({key, position});
}

void BPTreeBuffer::clear()
{
    map_.clear();
}

std::vector<BufferSearch> BPTreeBuffer::search(key_type key) const
{
    std::vector<BufferSearch> out;
    auto it = map_.lower_bound({key, std::numeric_limits<position_type>::min()});
    for (; it != map_.end() && it->first.first == key; ++it)
        out.push_back({it->first.second, it->second});
    return out;
}

std::vector<BufferEntry> BPTreeBuffer::get_data()
{
    std::vector<BufferEntry> out;
    out.reserve(map_.size());
    for (const auto &[kp, state] : map_)
        out.push_back({kp.first, kp.second, state});
    return out;
}
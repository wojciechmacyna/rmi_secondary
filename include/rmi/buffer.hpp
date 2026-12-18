#ifndef BUFFER_HPP
#define BUFFER_HPP

#include <map>
#include <optional>
#include <vector>
#include "types.hpp"
#include <tlx/container/btree_map.hpp>

enum class EntryState : std::uint8_t
{
    Alive,
    Dead
};

struct BufferEntry
{
    key_type key;
    position_type pos;
    EntryState state;
};

struct BufferSearch
{
    position_type pos;
    EntryState state;
};

class Buffer
{
public:
    Buffer() = default;
    virtual ~Buffer() = default;

    virtual void put(key_type key, position_type position, EntryState state) = 0;
    virtual void remove(key_type key, position_type position) = 0;
    virtual void clear() = 0;
    virtual std::vector<BufferSearch> search(key_type key) const = 0;
    virtual std::vector<BufferEntry> get_data() = 0;
    virtual std::size_t size() const = 0;
};

class MapBuffer : public Buffer
{
public:
    MapBuffer() = default;
    ~MapBuffer() override = default;

    void put(key_type key, position_type position, EntryState state) override;
    void remove(key_type key, position_type position) override;
    void clear() override;
    std::vector<BufferSearch> search(key_type key) const override;
    std::vector<BufferEntry> get_data() override;
    std::size_t size() const override
    {
        return data_.size();
    }

private:
    tlx::btree_map<std::pair<key_type, position_type>, EntryState> data_;
};

class BPTreeBuffer : public Buffer
{
public:
    BPTreeBuffer() = default;
    ~BPTreeBuffer() override = default;

    void put(key_type key, position_type position, EntryState state) override;
    void remove(key_type key, position_type position) override;
    void clear() override;
    std::vector<BufferSearch> search(key_type key) const override;
    std::vector<BufferEntry> get_data() override;
    virtual std::size_t size() const override
    {
        return map_.size();
    }

private:
    tlx::btree_map<std::pair<key_type, position_type>, EntryState> map_;
};

#endif // BUFFER_HPP
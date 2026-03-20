// Blackhole device open, TLB setup, and TLB-addressed read/write.
//

#include "bh_device.h"
#include <errno.h>
#include <fcntl.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>


// thankfully a lot of this work is done for us since we have the /dev/tt, we just open fd
bh_device_t *bh_device_open(const char *path) {
    int fd = open(path, O_RDWR | O_CLOEXEC);
    if (fd < 0)
        return NULL;

    struct tenstorrent_get_device_info info;
    memset(&info, 0, sizeof(info));
    info.in.output_size_bytes = sizeof(info.out);
    // ensure device is bh
    if (ioctl(fd, TENSTORRENT_IOCTL_GET_DEVICE_INFO, &info) < 0 ||
        info.out.vendor_id != PCI_VENDOR_ID_TENSTORRENT ||
        info.out.device_id != PCI_DEVICE_ID_BLACKHOLE) {
        close(fd);
        return NULL;
    }

    struct tenstorrent_allocate_tlb alloc;
    memset(&alloc, 0, sizeof(alloc));
    alloc.in.size = TLB_2M_SIZE;
    if (ioctl(fd, TENSTORRENT_IOCTL_ALLOCATE_TLB, &alloc) < 0) {
        close(fd);
        return NULL;
    }

    uint8_t res_to_map[8] = {0};
    struct tenstorrent_mapping mappings[9];
    mappings[0].mapping_size = 8;
    if (ioctl(fd, TENSTORRENT_IOCTL_QUERY_MAPPINGS, &mappings[0].mapping_size) >= 0) {
        for (unsigned i = 1; i < 9; ++i) {
            uint32_t r = mappings[i].mapping_id;
            if (r < 8) res_to_map[r] = i;
        }
    }
    mappings[0].mapping_size = 0;
    struct tenstorrent_mapping *bar0uc = &mappings[res_to_map[TENSTORRENT_MAPPING_RESOURCE0_UC]];
    if (bar0uc->mapping_size < TLB_CONFIG_ADDR_END) {
        close(fd);
        return NULL;
    }

    long page = sysconf(_SC_PAGESIZE);
    if (page <= 1) page = 4096;
    size_t hdr_sz  = ((sizeof(bh_device_t) - 1) / (size_t)page + 1) * (size_t)page;
    size_t b0_base = (TLB_CONFIG_ADDR / (size_t)page) * (size_t)page;
    size_t b0_sz   = ((TLB_CONFIG_ADDR_END - b0_base - 1) / (size_t)page + 1) * (size_t)page;
    size_t tlb_sz  = ((TLB_2M_SIZE - 1) / (size_t)page + 1) * (size_t)page;
    size_t total   = hdr_sz + b0_sz + tlb_sz;

    void *mem = mmap(NULL, total, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) {
        close(fd);
        return NULL;
    }
    if (mprotect(mem, hdr_sz, PROT_READ | PROT_WRITE) != 0) {
        munmap(mem, total);
        close(fd);
        return NULL;
    }
    if (mmap((char *)mem + hdr_sz, b0_sz, PROT_READ | PROT_WRITE,
             MAP_SHARED | MAP_FIXED, fd, bar0uc->mapping_base + b0_base) == MAP_FAILED) {
        munmap(mem, total);
        close(fd);
        return NULL;
    }
    if (mmap((char *)mem + hdr_sz + b0_sz, TLB_2M_SIZE, PROT_READ | PROT_WRITE,
             MAP_SHARED | MAP_FIXED, fd, alloc.out.mmap_offset_uc) == MAP_FAILED) {
        munmap(mem, total);
        close(fd);
        return NULL;
    }

    volatile uint32_t *tlb_reconf =
        (volatile uint32_t *)((char *)mem + hdr_sz + (TLB_CONFIG_ADDR - b0_base));

    if (alloc.out.id < 32)
        tlb_reconf[(TLB_CONFIG_STRIDE_ADDR - TLB_CONFIG_ADDR) / 4 + alloc.out.id] = 0;

    tlb_reconf += alloc.out.id * 3;
    tlb_reconf[2] = (1u << 6);

    // populate bh_device_t struct

    bh_device_t *dev = (bh_device_t *)mem;
    dev->fd               = fd;
    dev->tlb_cfg[0]       = tlb_reconf[0];
    dev->tlb_cfg[1]       = tlb_reconf[1];
    dev->tlb_reconfigure  = tlb_reconf;
    dev->tlb              = (char *)mem + hdr_sz + b0_sz;
    dev->total_mmap_size  = total;
    return dev;
}

void bh_device_close(bh_device_t *dev) {
    if (!dev) return;
    close(dev->fd);
    munmap(dev, dev->total_mmap_size);
}

void bh_set_tlb_xy(bh_device_t *dev, unsigned x, unsigned y) {
    uint32_t c1 = dev->tlb_cfg[1];
    uint32_t xy = (c1 & 0x7ff) + ((x & 0x3f) << 11) + ((y & 0x3f) << 17);
    if (xy != c1) {
        dev->tlb_reconfigure[1] = xy;
        dev->tlb_cfg[1] = xy;
    }
}

char *bh_set_tlb_addr(bh_device_t *dev, uint64_t addr) {
    uint32_t addr_lo  = (uint32_t)(addr & 0x1fffff);
    uint32_t addr_mid = (uint32_t)(addr >> 21);
    uint32_t addr_hi  = (uint32_t)(addr >> 53);

    uint32_t c0 = dev->tlb_cfg[0];
    uint32_t c1 = dev->tlb_cfg[1];
    addr_hi += c1 & 0xfffff800;

    volatile uint32_t *reconf = dev->tlb_reconfigure;
    if (addr_mid != c0) {
        reconf[0] = addr_mid;
        dev->tlb_cfg[0] = addr_mid;
    }
    if (addr_hi != c1) {
        reconf[1] = addr_hi;
        dev->tlb_cfg[1] = addr_hi;
    }
    return dev->tlb + addr_lo;
}

void bh_tlb_write_u32(bh_device_t *dev, uint64_t addr, uint32_t val) {
    *(volatile uint32_t *)bh_set_tlb_addr(dev, addr) = val;
}

uint32_t bh_tlb_read_u32(bh_device_t *dev, uint64_t addr) {
    return *(volatile uint32_t *)bh_set_tlb_addr(dev, addr);
}

uint64_t bh_host_nanos(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

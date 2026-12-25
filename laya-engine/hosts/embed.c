/* Embedding the engine in a C program: cc -O2 embed.c liblaya_engine.a -lpthread -lm -ldl -o embed; ./embed <image> '<request json>' */
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
extern uint8_t *laya_alloc(size_t); extern int laya_open(void), laya_begin(void), laya_feed(void); extern void laya_threads(size_t);
extern size_t laya_need(void), laya_need_offset(void), laya_out_len(void); extern const char *laya_out_ptr(void);
static int out(int code) { printf("%.*s\n", (int)laya_out_len(), laya_out_ptr()); return code; }
int main(int c, char **v) {
  struct stat st; int fd = c == 3 ? open(v[1], O_RDONLY) : -1; if (fd < 0 || fstat(fd, &st)) return 2;
  const uint8_t *img = mmap(0, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0); uint32_t head; memcpy(&head, img + 8, 4);
  memcpy(laya_alloc(head), img, head); if (laya_open()) return out(1);
  laya_threads(4);
  memcpy(laya_alloc(strlen(v[2])), v[2], strlen(v[2])); if (laya_begin()) return out(1);
  for (size_t n; (n = laya_need());) { memcpy(laya_alloc(n), img + laya_need_offset(), n); if (laya_feed()) return out(1); }
  return out(0);
}

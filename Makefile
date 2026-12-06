NAME = main
OBJ = obj
BIN = bin
LIBDIR = lib
LIB = $(LIBDIR)/libmat.a

CFLAGS = -O2 -Wall -Wextra -pthread -Imat/include -Ivendor/rng
LDFLAGS =
LDLIBS = -pthread
ARFLAGS = rcs

EXE = $(BIN)/$(NAME)

APP_SRCS = main.c
LIB_SRCS = $(wildcard mat/src/*.c)
VENDOR_SRCS = $(wildcard vendor/rng/*.c)
BENCH_SRCS = $(wildcard benchmark/*.c)

APP_OBJS = $(patsubst %.c,$(OBJ)/%.o,$(APP_SRCS))
LIB_OBJS = $(patsubst %.c,$(OBJ)/%.o,$(LIB_SRCS))
VENDOR_OBJS = $(patsubst %.c,$(OBJ)/%.o,$(VENDOR_SRCS))
BENCH_OBJS = $(patsubst benchmark/%.c,$(OBJ)/benchmark/%.o,$(BENCH_SRCS))
BENCH_BINS = $(patsubst benchmark/%.c,$(BIN)/%,$(BENCH_SRCS))
DEPS = $(APP_OBJS:.o=.d) $(LIB_OBJS:.o=.d) $(VENDOR_OBJS:.o=.d) \
       $(BENCH_OBJS:.o=.d)

all: $(EXE)

lib: $(LIB)

bench: $(BENCH_BINS)

$(LIB): $(LIB_OBJS)
	@mkdir -p $(@D)
	$(AR) $(ARFLAGS) $@ $^

$(EXE): $(APP_OBJS) $(VENDOR_OBJS) $(LIB)
	@mkdir -p $(@D)
	$(CC) $(LDFLAGS) $(APP_OBJS) $(VENDOR_OBJS) $(LIB) $(LDLIBS) -o $@

$(BIN)/%: $(OBJ)/benchmark/%.o $(VENDOR_OBJS) $(LIB)
	@mkdir -p $(@D)
	$(CC) $(LDFLAGS) $^ $(LDLIBS) -o $@

$(OBJ)/%.o: %.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) $< -c -MMD -o $@

run: $(EXE)
	@$(EXE)

hot:
	@find . -type f \( -name '*.c' -o -name '*.h' \) \
		-not -path './$(OBJ)/*' -not -path './$(BIN)/*' \
		-not -path './$(LIBDIR)/*' | entr -c make run

clean:
	@rm -rf $(BIN) $(OBJ) $(LIBDIR)

cdb: clean
	@bear -- $(MAKE) all bench

-include $(DEPS)

.PHONY: all lib bench run hot clean cdb
.SECONDARY: $(APP_OBJS) $(LIB_OBJS) $(VENDOR_OBJS) $(BENCH_OBJS)

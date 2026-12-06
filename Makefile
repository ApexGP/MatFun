NAME = main
OBJ = obj
BIN = bin
LIBDIR = lib
LIB = $(LIBDIR)/libmat.a

CFLAGS = -O3 -Wall -Wextra -pthread -Imat/include -Imat/src -Ivendor/rng
LDFLAGS =
LDLIBS = -pthread
ARFLAGS = rcs

EXE = $(BIN)/$(NAME)

APP_SRCS = main.c
LIB_SRCS = $(wildcard mat/src/*.c mat/src/*/*.c)
VENDOR_SRCS = $(wildcard vendor/rng/*.c)
BENCH_SRCS = $(wildcard benchmark/*.c)
TEST_SRCS = $(wildcard tests/*.c)

APP_OBJS = $(patsubst %.c,$(OBJ)/%.o,$(APP_SRCS))
LIB_OBJS = $(patsubst %.c,$(OBJ)/%.o,$(LIB_SRCS))
VENDOR_OBJS = $(patsubst %.c,$(OBJ)/%.o,$(VENDOR_SRCS))
BENCH_OBJS = $(patsubst benchmark/%.c,$(OBJ)/benchmark/%.o,$(BENCH_SRCS))
BENCH_BINS = $(patsubst benchmark/%.c,$(BIN)/%,$(BENCH_SRCS))
TEST_OBJS = $(patsubst tests/%.c,$(OBJ)/tests/%.o,$(TEST_SRCS))
TEST_BINS = $(patsubst tests/%.c,$(BIN)/%,$(TEST_SRCS))
DEPS = $(APP_OBJS:.o=.d) $(LIB_OBJS:.o=.d) $(VENDOR_OBJS:.o=.d) \
       $(BENCH_OBJS:.o=.d) $(TEST_OBJS:.o=.d)

all: $(EXE)

lib: $(LIB)

bench: $(BENCH_BINS)

test: $(TEST_BINS)
	@for t in $(TEST_BINS); do $$t || exit 1; done

$(LIB): $(LIB_OBJS)
	@mkdir -p $(@D)
	$(AR) $(ARFLAGS) $@ $^

$(EXE): $(APP_OBJS) $(VENDOR_OBJS) $(LIB)
	@mkdir -p $(@D)
	$(CC) $(LDFLAGS) $(APP_OBJS) $(VENDOR_OBJS) $(LIB) $(LDLIBS) -o $@

$(BENCH_BINS): $(BIN)/%: $(OBJ)/benchmark/%.o $(VENDOR_OBJS) $(LIB)
	@mkdir -p $(@D)
	$(CC) $(LDFLAGS) $^ $(LDLIBS) -o $@

$(TEST_BINS): $(BIN)/%: $(OBJ)/tests/%.o $(VENDOR_OBJS) $(LIB)
	@mkdir -p $(@D)
	$(CC) $(LDFLAGS) $^ $(LDLIBS) -lm -o $@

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
	@bear -- $(MAKE) all bench $(TEST_BINS)

-include $(DEPS)

.PHONY: all lib bench test run hot clean cdb
.SECONDARY: $(APP_OBJS) $(LIB_OBJS) $(VENDOR_OBJS) $(BENCH_OBJS) $(TEST_OBJS)

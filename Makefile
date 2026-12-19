NAME = main
OBJ = obj
BIN = bin
LIBDIR = lib
LIB = $(LIBDIR)/libmat.a

# Parallel build by default (override with `make -jN` or `make JOBS=N`).
# Skipped when `clean` is in the same invocation to avoid clean/build races.
ifeq ($(origin JOBS), undefined)
JOBS := $(shell nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 1)
endif
ifeq ($(filter -j% --jobserver%,$(MAKEFLAGS)),)
ifeq ($(filter clean,$(MAKECMDGOALS)),)
MAKEFLAGS += -j$(JOBS)
endif
endif

CFLAGS = -std=c11 -O3 -Wall -Wextra -Wpedantic -pthread \
         -Imat/include -Imat/src -Ivendor/rng -Ivendor/timer
# Linux glibc hides POSIX APIs (clock_gettime, setenv) under strict -std=c11;
# do NOT define _POSIX_C_SOURCE on macOS, where it hides Darwin extensions
# (_SC_NPROCESSORS_ONLN, pthread_set_qos_class_self_np).
ifeq ($(shell uname -s),Linux)
CFLAGS += -D_POSIX_C_SOURCE=200809L
endif
LDFLAGS =
LDLIBS = -pthread
ARFLAGS = rcs

EXE = $(BIN)/$(NAME)

APP_SRCS = main.c
LIB_SRCS = $(wildcard mat/src/*.c mat/src/*/*.c)
VENDOR_SRCS = $(wildcard vendor/rng/*.c)
BENCH_SRCS = $(wildcard benchmark/*.c benchmark/*/*.c)
TEST_SRCS = $(wildcard tests/*.c)

APP_OBJS = $(patsubst %.c,$(OBJ)/%.o,$(APP_SRCS))
LIB_OBJS = $(patsubst %.c,$(OBJ)/%.o,$(LIB_SRCS))
VENDOR_OBJS = $(patsubst %.c,$(OBJ)/%.o,$(VENDOR_SRCS))
BENCH_OBJS = $(patsubst %.c,$(OBJ)/%.o,$(BENCH_SRCS))
BENCH_BINS = $(patsubst %.c,$(BIN)/%,$(BENCH_SRCS))
TEST_OBJS = $(patsubst tests/%.c,$(OBJ)/tests/%.o,$(TEST_SRCS))
TEST_BINS = $(patsubst tests/%.c,$(BIN)/%,$(TEST_SRCS))

SAN_CFLAGS = $(filter-out -O3,$(CFLAGS)) -O2 -g -fsanitize=address,undefined
TSAN_CFLAGS = $(filter-out -O3,$(CFLAGS)) -O2 -g -fsanitize=thread

SAN_LIB_OBJS = $(patsubst %.c,$(OBJ)/san/%.o,$(LIB_SRCS) $(VENDOR_SRCS))
SAN_TEST_OBJS = $(patsubst %.c,$(OBJ)/san/%.o,$(TEST_SRCS))
SAN_TEST_BINS = $(patsubst tests/%.c,$(BIN)/san/%,$(TEST_SRCS))

TSAN_LIB_OBJS = $(patsubst %.c,$(OBJ)/tsan/%.o,$(LIB_SRCS) $(VENDOR_SRCS))
TSAN_TEST_OBJS = $(patsubst %.c,$(OBJ)/tsan/%.o,$(TEST_SRCS))
TSAN_TEST_BINS = $(patsubst tests/%.c,$(BIN)/tsan/%,$(TEST_SRCS))

DEPS = $(APP_OBJS:.o=.d) $(LIB_OBJS:.o=.d) $(VENDOR_OBJS:.o=.d) \
       $(BENCH_OBJS:.o=.d) $(TEST_OBJS:.o=.d) \
       $(SAN_LIB_OBJS:.o=.d) $(SAN_TEST_OBJS:.o=.d) \
       $(TSAN_LIB_OBJS:.o=.d) $(TSAN_TEST_OBJS:.o=.d)

all: $(EXE)

lib: $(LIB)

bench: $(BENCH_BINS)

test: $(TEST_BINS)
	@for t in $(TEST_BINS); do $$t || exit 1; done

sanitize: $(SAN_TEST_BINS)
	@for t in $(SAN_TEST_BINS); do $$t || exit 1; done

tsan: $(TSAN_TEST_BINS)
	@for t in $(TSAN_TEST_BINS); do $$t || exit 1; done

$(LIB): $(LIB_OBJS)
	@mkdir -p $(@D)
	$(AR) $(ARFLAGS) $@ $^

$(EXE): $(APP_OBJS) $(VENDOR_OBJS) $(LIB)
	@mkdir -p $(@D)
	$(CC) $(LDFLAGS) $(APP_OBJS) $(VENDOR_OBJS) $(LIB) $(LDLIBS) -o $@

$(BENCH_BINS): $(BIN)/%: $(OBJ)/%.o $(VENDOR_OBJS) $(LIB)
	@mkdir -p $(@D)
	$(CC) $(LDFLAGS) $^ $(LDLIBS) -o $@

$(TEST_BINS): $(BIN)/%: $(OBJ)/tests/%.o $(VENDOR_OBJS) $(LIB)
	@mkdir -p $(@D)
	$(CC) $(LDFLAGS) $^ $(LDLIBS) -lm -o $@

$(OBJ)/%.o: %.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) $< -c -MMD -o $@

$(BIN)/san/%: $(OBJ)/san/tests/%.o $(SAN_LIB_OBJS)
	@mkdir -p $(@D)
	$(CC) $(SAN_CFLAGS) $^ $(LDLIBS) -lm -o $@

$(OBJ)/san/%.o: %.c
	@mkdir -p $(@D)
	$(CC) $(SAN_CFLAGS) $< -c -MMD -o $@

$(BIN)/tsan/%: $(OBJ)/tsan/tests/%.o $(TSAN_LIB_OBJS)
	@mkdir -p $(@D)
	$(CC) $(TSAN_CFLAGS) $^ $(LDLIBS) -lm -o $@

$(OBJ)/tsan/%.o: %.c
	@mkdir -p $(@D)
	$(CC) $(TSAN_CFLAGS) $< -c -MMD -o $@

run: $(EXE)
	@$(EXE)

hot:
	@find . -type f \( -name '*.c' -o -name '*.h' \) \
		-not -path './$(OBJ)/*' -not -path './$(BIN)/*' \
		-not -path './$(LIBDIR)/*' | entr -c make run

clean:
	@rm -rf $(BIN) $(OBJ) $(LIBDIR)

cdb:
	@bear -- $(MAKE) -B all bench $(TEST_BINS)

-include $(DEPS)

.PHONY: all lib bench test sanitize tsan run hot clean cdb
.SECONDARY: $(APP_OBJS) $(LIB_OBJS) $(VENDOR_OBJS) $(BENCH_OBJS) $(TEST_OBJS) \
            $(SAN_LIB_OBJS) $(SAN_TEST_OBJS) $(TSAN_LIB_OBJS) $(TSAN_TEST_OBJS)

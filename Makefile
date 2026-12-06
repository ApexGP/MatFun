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

APP_OBJS = $(patsubst %.c,$(OBJ)/%.o,$(APP_SRCS))
LIB_OBJS = $(patsubst %.c,$(OBJ)/%.o,$(LIB_SRCS))
VENDOR_OBJS = $(patsubst %.c,$(OBJ)/%.o,$(VENDOR_SRCS))
DEPS = $(APP_OBJS:.o=.d) $(LIB_OBJS:.o=.d) $(VENDOR_OBJS:.o=.d)

all: $(EXE)

lib: $(LIB)

$(LIB): $(LIB_OBJS)
	@mkdir -p $(@D)
	$(AR) $(ARFLAGS) $@ $^

$(EXE): $(APP_OBJS) $(VENDOR_OBJS) $(LIB)
	@mkdir -p $(@D)
	$(CC) $(LDFLAGS) $(APP_OBJS) $(VENDOR_OBJS) $(LIB) $(LDLIBS) -o $@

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
	@bear -- $(MAKE) all

-include $(DEPS)

.PHONY: all lib run hot clean cdb
.SECONDARY: $(APP_OBJS) $(LIB_OBJS) $(VENDOR_OBJS)

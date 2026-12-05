#!/bin/sh
exec /opt/jimbo/lib/ld-linux-x86-64.so.2 \
  --library-path /opt/jimbo/lib \
  /opt/jimbo/bin/bench "$@"

#ifndef VELRI_LIB_ROWS_H
#define VELRI_LIB_ROWS_H
#include <velri_lib/io.h>

/* Optional prefetch yields to streamed execution, including the compute
 * between reads. No block device topology is assumed. */
void velri_stream_enter(void);
void velri_stream_leave(void);
bool velri_stream_active(void);

/* A non-null pending reader owns its submit lock until the same thread
 * joins it. All request storage stays borrowed until that join. */
velri_sys_io_status velri_rows_begin(const velri_sys_row_request *requests, size_t n,
                                     size_t urgent, velri_sys_row_reader **pending);
velri_sys_io_status velri_rows_join(velri_sys_row_reader *reader);
size_t velri_rows_stride(const velri_sys_row_table *table);
#endif

/* Scan one byte chunk of a historical UTF-8 JSON array. Return only the
 * offsets of its top-level object boundaries. The caller hashes exact bytes.
 * State spans chunks, including a trailing escape inside a quoted string. */
#include <ctype.h>
#include <stdint.h>
#include <stddef.h>
enum { BEFORE, VALUE_OR_END, VALUE, ROW, DELIMITER, END };
struct scanner { int state, depth, quoted, escape; };
int scan(struct scanner *s, const unsigned char *data, int length,
         int32_t *positions, int capacity) {
    int count=0;
    for (int i=0;i<length;i++) {
        unsigned char c=data[i];
        if (s->state==ROW) {
            if (s->quoted) {
                if (s->escape) s->escape=0;
                else if (c=='\\') s->escape=1;
                else if (c=='"') s->quoted=0;
            } else if (c=='"') s->quoted=1;
            else if (c=='{' || c=='[') s->depth++;
            else if (c=='}' || c==']') {
                if (--s->depth==0) {
                    if (c!='}' || count==capacity) return -1;
                    positions[count++]=i+1;
                    s->state=DELIMITER;
                }
            }
            continue;
        }
        if (c==' ' || c=='\n' || c=='\r' || c=='\t') continue;
        if (s->state==BEFORE && c=='[') s->state=VALUE_OR_END;
        else if ((s->state==VALUE_OR_END || s->state==VALUE) && c=='{') {
            if(count==capacity) return -1;
            positions[count++]=-i-1; s->state=ROW; s->depth=1;
        } else if ((s->state==VALUE_OR_END || s->state==DELIMITER) && c==']') s->state=END;
        else if (s->state==DELIMITER && c==',') s->state=VALUE;
        else return -1;
    }
    return count;
}

//! Emit the frozen integer model as a straight-line DP4A kernel. No device
//! weight buffers, file loading or runtime CUDA toolkit required.
use crate::prior::{Layer, FIRST, HIDDEN, OUT};
use std::fmt::Write;

pub(super) fn kernel() -> String {
    let mut ptx = String::from(
        r#"
.version 7.0
.target sm_70
.address_size 64
.visible .entry prior(.param .u64 input, .param .u64 output, .param .u32 count) {
 .reg .pred %end;
 .reg .b32 %x<8>, %y<8>, %a, %w, %i, %j, %n;
 .reg .b64 %src, %dst, %off;
 ld.param.u64 %src,[input];
 ld.param.u64 %dst,[output];
 ld.param.u32 %n,[count];
 mov.u32 %i,%ctaid.x;
 mov.u32 %j,%tid.x;
 mad.lo.u32 %i,%i,128,%j;
 setp.ge.u32 %end,%i,%n;
 @%end ret;
 mul.wide.u32 %off,%i,16;
 add.u64 %src,%src,%off;
 mul.wide.u32 %off,%i,2;
 add.u64 %dst,%dst,%off;
 ld.global.v4.u32 {%x0,%x1,%x2,%x3},[%src];
"#,
    );
    emit(&mut ptx, &FIRST, "x", Some("y"));
    emit(&mut ptx, &HIDDEN, "y", Some("x"));
    emit(&mut ptx, &OUT, "x", None);
    ptx.push_str(" ret;\n}\n");
    ptx
}

fn emit<const I: usize, const O: usize>(
    s: &mut String,
    layer: &Layer<I, O>,
    input: &str,
    output: Option<&str>,
) {
    for (j, weights) in layer.weights.iter().enumerate() {
        writeln!(s, " mov.s32 %a,{};", layer.bias[j] + 32).unwrap();
        for (i, w) in weights.chunks_exact(4).enumerate() {
            let word = i32::from_le_bytes([w[0] as u8, w[1] as u8, w[2] as u8, w[3] as u8]);
            writeln!(
                s,
                " mov.s32 %w,{word};\n dp4a.s32.s32 %a,%{input}{i},%w,%a;"
            )
            .unwrap();
        }
        s.push_str(" shr.s32 %a,%a,6;\n min.s32 %a,%a,127;\n");
        if let Some(out) = output {
            let idx = j / 4;
            s.push_str(" max.s32 %a,%a,0;\n");
            if j % 4 == 0 {
                writeln!(s, " mov.b32 %{out}{idx},%a;").unwrap();
            } else {
                writeln!(
                    s,
                    " shl.b32 %a,%a,{};\n or.b32 %{out}{idx},%{out}{idx},%a;",
                    (j % 4) * 8
                )
                .unwrap();
            }
        } else {
            writeln!(s, " max.s32 %a,%a,-128;\n st.global.u8 [%dst+{j}],%a;").unwrap();
        }
    }
}

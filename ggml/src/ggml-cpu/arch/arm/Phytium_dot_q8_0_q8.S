
.arch armv8-a
    .text
    .align 4
    .global ggml_vec_dot_q8_0_q8_0
    .type ggml_vec_dot_q8_0_q8_0, %function

// ==============================================================================
// void ggml_vec_dot_q8_0_q8_0(
//     int n,           // -> w0
//     float * s,       // -> x1
//     size_t bs,       // -> x2 (UNUSED)
//     const void * vx, // -> x3 (映射为 const block_q8_0 * x)
//     size_t bx,       // -> x4 (UNUSED)
//     const void * vy, // -> x5 (映射为 const block_q8_0 * y)
//     size_t by,       // -> x6 (UNUSED)
//     int nrc          // -> w7 (UNUSED)
// )
// ==============================================================================
ggml_vec_dot_q8_0_q8_0:
    // const int qk = QK8_0; (32)
    // const int nb = n / qk;

//入栈代码
    sub sp, sp, #128
    stp q8, q9, [sp, #0]
    stp q10, q11, [sp, #32]
    stp q12, q13, [sp, #64]
    stp q14, q15, [sp, #96]

    asr w8, w0, #5                  // w8 (nb) = n >> 5 (即除以 32)

    // float32x4_t sumv0 = {0}, sumv1 = {0}, sumv2 = {0}, sumv3 = {0};
    movi v0.4s, #0
    movi v1.4s, #0
    movi v2.4s, #0
    movi v3.4s, #0

    // 计算主循环次数: loop_count = nb / 4
    asr w9, w8, #2                  // w9 = nb >> 2
    cbz w9, .L_tail_check           // 如果 loop_count == 0，直接跳到处理剩余块

    //提取一个循环
    subs w9, w9, #1


    ldr h4,  [x3]                       // 读 x0->d 进 h4
    ldr h28, [x5]                       // 读 y0->d 进 h24 (暂存)
    add x3, x3, #2; 
    add x5, x5, #2
    /*
    fcvt s4, h4; 
    fcvt s28, h28
    fmul s4, s4, s28                    // delta0 存入 s4
    */
    ld1 {v8.16b, v9.16b},   [x3], #32   // x0 填入 v8, v9
    ld1 {v16.16b, v17.16b}, [x5], #32   // y0 填入 v16, v17

    fcvt s4, h4; 
    fcvt s28, h28
//    fmul s4, s4, s28                    // delta0 存入 s4


    // --- 加载 Block 1 ---
    ldr h5,  [x3]                       // 读 x1->d 进 h5
    ldr h29, [x5]                       // 复用 h24
    add x3, x3, #2; 
    add x5, x5, #2
    /*
    fcvt s5, h5; 
    fcvt s29, h29
    fmul s5, s5, s29                    // delta1 存入 s5
    */
    ld1 {v10.16b, v11.16b}, [x3], #32   // x1 填入 v10, v11
    ld1 {v18.16b, v19.16b}, [x5], #32   // y1 填入 v18, v19

    fcvt s5, h5; 
    fcvt s29, h29
    //计算上一次的
    fmul s4, s4, s28                    // delta0 存入 s4
//    fmul s5, s5, s29                    // delta1 存入 s5

    // --- 加载 Block 2 ---
    ldr h6,  [x3]                       // 读 x2->d 进 h6
    ldr h30, [x5]
    add x3, x3, #2; 
    add x5, x5, #2
    /*
    fcvt s6, h6; 
    fcvt s30, h30
    fmul s6, s6, s30                    // delta2 存入 s6
    */
    ld1 {v12.16b, v13.16b}, [x3], #32   // x2 填入 v12, v13
    ld1 {v20.16b, v21.16b}, [x5], #32   // y2 填入 v20, v21

    fcvt s6, h6; 
    fcvt s30, h30
    //计算上一次的
    fmul s5, s5, s29                    // delta1 存入 s5  
//    fmul s6, s6, s30                    // delta2 存入 s6

    // --- 加载 Block 3 ---
    ldr h7,  [x3]                       // 读 x3->d 进 h7
    ldr h31, [x5]
    add x3, x3, #2; 
    add x5, x5, #2
/*
    fcvt s7, h7; 
    fcvt s31, h31
    fmul s7, s7, s31                    // delta3 存入 s7
    */
    ld1 {v14.16b, v15.16b}, [x3], #32   // x3 填入 v14, v15
    ld1 {v22.16b, v23.16b}, [x5], #32   // y3 填入 v22, v23

    //计算上一次的
    fmul s6, s6, s30                    // delta2 存入 s6

    fcvt s7, h7; 
    fcvt s31, h31

    //这个先放这还没想好
    fmul s7, s7, s31                    // delta3 存入 s7
//    fmul s7, s7, s31                    // delta3 存入 s7

/*
    fmul s4, s4, s28   
    fmul s5, s5, s29 
    fmul s6, s6, s30
    fmul s7, s7, s31
*/
    // 💥 至此，v0-v23 全满！数据完全就绪，绝没有任何加载延迟会拖累后续的运算！

    // ===================================================================
    // 【 第二阶段：高密度 ALU 轰炸 - 组 A (Block 0 & 1) 】
    // 集中发射同类指令，最大化利用 NEON 乘法器阵列
    // ===================================================================

    
    // 集中执行所有 smull (乘法)
    smull  v24.8h, v8.8b,   v16.8b      // Block 0
    smull2 v25.8h, v8.16b,  v16.16b
    smull  v26.8h, v9.8b,   v17.8b
    smull2 v27.8h, v9.16b,  v17.16b

    smull  v28.8h, v10.8b,  v18.8b      // Block 1
    smull2 v29.8h, v10.16b, v18.16b
    smull  v30.8h, v11.8b,  v19.8b
    smull2 v31.8h, v11.16b, v19.16b

    // 集中执行所有 saddlp (相邻累加)
    saddlp v24.4s, v24.8h
    saddlp v25.4s, v25.8h
    saddlp v26.4s, v26.8h
    saddlp v27.4s, v27.8h
    saddlp v28.4s, v28.8h
    saddlp v29.4s, v29.8h
    saddlp v30.4s, v30.8h
    saddlp v31.4s, v31.8h

    // 集中执行所有 add (归约求和)
    /*
    复用加速
    add v24.4s, v24.4s, v25.4s
    add v26.4s, v26.4s, v27.4s
    add v28.4s, v28.4s, v29.4s
    add v30.4s, v30.4s, v31.4s

    add v24.4s, v24.4s, v26.4s
    add v28.4s, v28.4s, v30.4s
    */
    add v8.4s, v24.4s, v25.4s
    add v9.4s, v26.4s, v27.4s
    add v10.4s, v28.4s, v29.4s
    add v11.4s, v30.4s, v31.4s


    add v8.4s, v8.4s, v9.4s
    add v10.4s, v10.4s, v11.4s

    // 集中转换为浮点并累加到最终结果
    /*
    穿插去了
    scvtf v24.4s, v24.4s
    scvtf v28.4s, v28.4s
    fmla v0.4s, v24.4s, v4.s[0]         // Block 0 收尾
    fmla v1.4s, v28.4s, v5.s[0]         // Block 1 收尾
    */

    // ===================================================================
    // 【 第三阶段：高密度 ALU 轰炸 - 组 B (Block 2 & 3) 】
    // 复用 v24-v31 草稿纸寄存器，处理剩余的两块数据
    // ===================================================================

    // 集中执行所有 smull (乘法)
    smull  v24.8h, v12.8b,  v20.8b      // Block 2
    smull2 v25.8h, v12.16b, v20.16b
    smull  v26.8h, v13.8b,  v21.8b
    smull2 v27.8h, v13.16b, v21.16b

//穿插
    scvtf v8.4s, v8.4s
    scvtf v10.4s, v10.4s


    smull  v28.8h, v14.8b,  v22.8b      // Block 3
    smull2 v29.8h, v14.16b, v22.16b
    smull  v30.8h, v15.8b,  v23.8b
    smull2 v31.8h, v15.16b, v23.16b

    // 集中执行所有 saddlp (相邻累加)
    saddlp v24.4s, v24.8h
    saddlp v25.4s, v25.8h
    saddlp v26.4s, v26.8h
    saddlp v27.4s, v27.8h


//穿插
    fmla v0.4s, v8.4s, v4.s[0]         // Block 0 收尾
    fmla v1.4s, v10.4s, v5.s[0]         // Block 1 收尾


    // 集中执行所有 add (归约求和)
    add v24.4s, v24.4s, v25.4s
    add v26.4s, v26.4s, v27.4s


    add v24.4s, v24.4s, v26.4s

    // 集中转换为浮点并累加到最终结果
    scvtf v24.4s, v24.4s

//==========================================================================================================================
.p2align 4
.L_main_loop:
    // ===================================================================
    // 【 第一阶段：纯粹的加载与 Delta 准备 (Load Phase) 】
    // 榨干 LSU 吞吐量，将 4 个块的数据全部提前装载进 32 个寄存器
    // 此时乘法器处于休息状态，LSU 达到带宽极限
    // ===================================================================
    //原来的delta计算是复用s24 我修改了
    // --- 加载 Block 0 ---

    ldr h4,  [x3]                       // 读 x0->d 进 h4
    ldr h14, [x5]                       // 读 y0->d 进 h24 (暂存)
    add x3, x3, #2; 
    add x5, x5, #2
    /*
    fcvt s4, h4; 
    fcvt s28, h28
    fmul s4, s4, s28                    // delta0 存入 s4
    */
    //加载block0
    ld1 {v8.16b, v9.16b},   [x3], #32   // x0 填入 v8, v9
    ld1 {v16.16b, v17.16b}, [x5], #32   // y0 填入 v16, v17

    fcvt s4, h4; 
    fcvt s14, h14
//    fmul s4, s4, s28                    // delta0 存入 s4
    fmla v2.4s, v24.4s, v6.s[0]         // Block 2 收尾


    // --- 加载 Block 1 ---
    ldr h5,  [x3]                       // 读 x1->d 进 h5
    ldr h15, [x5]                       // 复用 h24
    add x3, x3, #2; 
    add x5, x5, #2

    saddlp v28.4s, v28.8h           // Block 3
    saddlp v29.4s, v29.8h
    saddlp v30.4s, v30.8h
    saddlp v31.4s, v31.8h

    // 集中执行所有 add (归约求和)


    /*
    fcvt s5, h5; 
    fcvt s29, h29
    fmul s5, s5, s29                    // delta1 存入 s5
    */
    //加载block1
    ld1 {v10.16b, v11.16b}, [x3], #32   // x1 填入 v10, v11 6-8个周期
    ld1 {v18.16b, v19.16b}, [x5], #32   // y1 填入 v18, v19

    fcvt s5, h5; 
    fcvt s15, h15

    // 集中执行所有 smull (乘法)
    smull  v24.8h, v8.8b,   v16.8b      // Block 0 4-5个周期
    smull2 v25.8h, v8.16b,  v16.16b
    smull  v26.8h, v9.8b,   v17.8b
    smull2 v27.8h, v9.16b,  v17.16b


    add v28.4s, v28.4s, v29.4s          // Block 3 的结果暂存到 v28
    add v30.4s, v30.4s, v31.4s


    add v30.4s, v28.4s, v30.4s          // Block 3 的结果暂存到 v25 (复用)

    // 集中转换为浮点并累加到最终结果

    scvtf v30.4s, v30.4s            // Block 3 的结果转换为浮点


    //计算上一次的
    fmul s4, s4, s14                    // delta0 存入 s4
//    fmul s5, s5, s29                    // delta1 存入 s5


    // --- 加载 Block 2 ---
    ldr h6,  [x3]                       // 读 x2->d 进 h6
    ldr h16, [x5]
    add x3, x3, #2; 
    add x5, x5, #2

    saddlp v24.4s, v24.8h               // Block 0  三个周期
    saddlp v25.4s, v25.8h
    saddlp v26.4s, v26.8h               // Block 0
    saddlp v27.4s, v27.8h

    /*
    fcvt s6, h6; 
    fcvt s30, h30
    fmul s6, s6, s30                    // delta2 存入 s6
    */

    //加载block2
    ld1 {v12.16b, v13.16b}, [x3], #32   // x2 填入 v12, v13
    ld1 {v20.16b, v21.16b}, [x5], #32   // y2 填入 v20, v21

   fmla v3.4s, v30.4s, v7.s[0]         // Block 3 收尾

    smull  v28.8h, v10.8b,  v18.8b      // Block 1
    smull2 v29.8h, v10.16b, v18.16b
    smull  v30.8h, v11.8b,  v19.8b
    smull2 v31.8h, v11.16b, v19.16b


    fcvt s6, h6; 
    fcvt s16, h16

    add v8.4s, v24.4s, v25.4s           // Block 0 的结果暂存到 v8
    add v9.4s, v26.4s, v27.4s           // Block 0 的结果暂存到 v9


    //计算上一次的
    fmul s5, s5, s15                    // delta1 存入 s5  
//    fmul s6, s6, s30                    // delta2 存入 s6


    saddlp v28.4s, v28.8h        // Block 1
    saddlp v29.4s, v29.8h
    saddlp v30.4s, v30.8h
    saddlp v31.4s, v31.8h

        //计算上一次的
    fmul s6, s6, s16                    // delta2 存入 s6

    smull  v16.8h, v12.8b,  v20.8b      // Block 2
    smull2 v17.8h, v12.16b, v20.16b
    smull  v18.8h, v13.8b,  v21.8b
    smull2 v19.8h, v13.16b, v21.16b

    add v10.4s, v28.4s, v29.4s          // Block 1 的结果暂存到 v10
    add v11.4s, v30.4s, v31.4s          // Block 1 的结果暂存到 v11

    add v8.4s, v8.4s, v9.4s         // Block 0 的结果暂存到 v8

    // --- 加载 Block 3 ---
    ldr h7,  [x3]                       // 读 x3->d 进 h7
    ldr h9, [x5]
    add x3, x3, #2; 
    add x5, x5, #2

    add v10.4s, v10.4s, v11.4s        // Block 1 的结果暂存到 v10  

    //读block3
    ld1 {v14.16b, v15.16b}, [x3], #32   // x3 填入 v14, v15
    ld1 {v22.16b, v23.16b}, [x5], #32   // y3 填入 v22, v23

    scvtf v8.4s, v8.4s                  // Block 0 的结果转换为浮点

    saddlp v16.4s, v16.8h            // Block 2
    saddlp v17.4s, v17.8h


    scvtf v10.4s, v10.4s                // Block 1 的结果转换为浮点

    saddlp v18.4s, v18.8h
    saddlp v19.4s, v19.8h 


    add v16.4s, v16.4s, v17.4s          // Block 2 的结果暂存到 v16
    add v18.4s, v18.4s, v19.4s

    fcvt s7, h7; 
    fcvt s9, h9

    fmla v0.4s, v8.4s, v4.s[0]         // Block 0 收尾

    add v24.4s, v16.4s, v18.4s          // Block 2 的结果暂存到 v24

    //这个先放这还没想好
    fmul s7, s7, s9                    // delta3 存入 s7

    scvtf v24.4s, v24.4s

    fmla v1.4s, v10.4s, v5.s[0]         // Block 1 收尾
//    fmul s7, s7, s31                    // delta3 存入 s7


    smull  v28.8h, v14.8b,  v22.8b      // Block 3
    smull2 v29.8h, v14.16b, v22.16b
    smull  v30.8h, v15.8b,  v23.8b
    smull2 v31.8h, v15.16b, v23.16b
 

    // ===================================================================
    // 【 循环控制 】
    // ===================================================================
    subs w9, w9, #1
    b.ne .L_main_loop

.L_tail_check:

//这段是出栈代码

    saddlp v28.4s, v28.8h           // Block 3
    saddlp v29.4s, v29.8h
    saddlp v30.4s, v30.8h
    saddlp v31.4s, v31.8h


    add v28.4s, v28.4s, v29.4s          // Block 3 的结果暂存到 v28
    add v30.4s, v30.4s, v31.4s


    add v30.4s, v28.4s, v30.4s          // Block 3 的结果暂存到 v25 (复用)

    // 集中转换为浮点并累加到最终结果

    scvtf v30.4s, v30.4s            // Block 3 的结果转换为浮点

   fmla v3.4s, v30.4s, v7.s[0]         // Block 3 收尾


    ldp q8, q9, [sp, #0]
    ldp q10, q11, [sp, #32]
    ldp q12, q13, [sp, #64]
    ldp q14, q15, [sp, #96]
    add sp, sp, #128

    fmla v2.4s, v24.4s, v6.s[0]         // Block 2 收尾

    // sumf = vaddvq_f32(sumv0) + vaddvq_f32(sumv1) + ...
    // 在汇编中，我们先把四个浮点向量两两相加
    fadd v0.4s, v0.4s, v1.4s
    fadd v2.4s, v2.4s, v3.4s
    fadd v0.4s, v0.4s, v2.4s        // 现在 v0 里有 4 个部分求和的值
    
    // 利用浮点两两相加指令，把 v0 的 4 个元素压平成 1 个标量 sumf (存放在 s0)
    ext v1.16b, v0.16b, v0.16b, #8  // 把高一半移下来
    fadd v0.2s, v0.2s, v1.2s        
    faddp s0, v0.2s                 // 最终累加标量落入 s0

    // 检查剩余的块： for (; ib < nb; ++ib)
    and w10, w8, #3                 // tail_count = nb % 4
    cbz w10, .L_end                 // 如果没有剩余块，直接结束

    .p2align 4
.L_tail_loop:
    // 对应 tail loop 里的单块处理
    ldr h4, [x3]                    // x[ib].d
    ldr h5, [x5]                    // y[ib].d
    add x3, x3, #2
    add x5, x5, #2
    ld1 {v16.16b, v17.16b}, [x3], #32
    ld1 {v18.16b, v19.16b}, [x5], #32
    
    fcvt s4, h4
    fcvt s5, h5
    fmul s4, s4, s5                 // 单个块的 delta

    // int sumi = 0;
    // for (int j = 0; j < qk; j++) { sumi += x... * y... }
    smull v24.8h, v16.8b, v18.8b
    smull2 v25.8h, v16.16b, v18.16b
    smull v26.8h, v17.8b, v19.8b
    smull2 v27.8h, v17.16b, v19.16b

    saddlp v24.4s, v24.8h
    saddlp v25.4s, v25.8h
    saddlp v26.4s, v26.8h
    saddlp v27.4s, v27.8h
    add v24.4s, v24.4s, v25.4s
    add v26.4s, v26.4s, v27.4s
    add v24.4s, v24.4s, v26.4s

    // 将 4 个 int32 累加成一个 int32 (真正的 int sumi)
    ext v25.16b, v24.16b, v24.16b, #8
    add v24.2s, v24.2s, v25.2s
    addp v24.2s, v24.2s, v24.2s     // sumi 目前存在整数槽 v24.s[0] 中

    // sumf += sumi * delta;
    scvtf s24, s24                  // 将 sumi 转换为 float32
    fmadd s0, s24, s4, s0           // s0 = (s24 * s4) + s0 (执行乘加并累加到全局的 s0)

    subs w10, w10, #1               // tail_count--
    b.ne .L_tail_loop

.L_end:
    // *s = sumf;
    str s0, [x1]                    // 将最终结果 s0 写回 指针 s 指向的内存

    ret                             // 函数平滑返回
    
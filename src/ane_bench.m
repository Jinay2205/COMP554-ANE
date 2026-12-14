// Private API names and MIL/blob conventions follow maderix/ANE (MIT).
// See THIRD_PARTY_NOTICES.md. Harness, validation, and experiment design are original.
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Accelerate/Accelerate.h>
#import <objc/runtime.h>
#import <objc/message.h>
#import <dlfcn.h>
#import <mach/mach_time.h>
#import <sys/sysctl.h>
#include <math.h>
#include <fenv.h>
#include <stdint.h>

static mach_timebase_info_data_t timebase;
static double now_ms(void) { return (double)mach_absolute_time()*timebase.numer/timebase.denom/1e6; }
static uint64_t rngstate;
static uint32_t random_u32(void) {
    rngstate ^= rngstate >> 12; rngstate ^= rngstate << 25; rngstate ^= rngstate >> 27;
    return (uint32_t)((rngstate * UINT64_C(2685821657736338717)) >> 32);
}
static float uniform_signed(void) { return ((random_u32() >> 8) / 8388608.0f) - 1.0f; }
static float fp16(float x) { return (float)(_Float16)x; }
static float qdq(float x, float scale) { return fp16(fmaxf(-128, fminf(127, nearbyintf(x / scale)))*scale); }
static void fail(NSString *message) { @throw [NSException exceptionWithName:@"ExperimentFailure" reason:message userInfo:nil]; }
static void require(BOOL value, NSString *message) { if (!value) fail(message); }
static void save_json(NSDictionary *record, NSString *path) {
    NSError *e=nil;
    NSData *data=[NSJSONSerialization dataWithJSONObject:record options:NSJSONWritingPrettyPrinted error:&e];
    if (!data) { fprintf(stderr,"JSON serialization: %s\n", e.description.UTF8String); exit(3); }
    if (path) {
        [[NSFileManager defaultManager] createDirectoryAtPath:path.stringByDeletingLastPathComponent withIntermediateDirectories:YES attributes:nil error:&e];
        if (![data writeToFile:path options:NSDataWritingAtomic error:&e]) { fprintf(stderr,"Write result: %s\n", e.description.UTF8String); exit(3); }
    } else { fwrite(data.bytes,1,data.length,stdout); fputc('\n',stdout); }
}
static NSDictionary *platform(void) {
    char name[256]={0}; size_t n=sizeof(name);
    NSString *chip=sysctlbyname("machdep.cpu.brand_string",name,&n,NULL,0)==0 ? @(name) : @"unknown";
    return @{@"chip":chip,@"memory_bytes":@(NSProcessInfo.processInfo.physicalMemory),@"cpu_count":@(NSProcessInfo.processInfo.processorCount),@"os":NSProcessInfo.processInfo.operatingSystemVersionString,@"thermal_state":@(NSProcessInfo.processInfo.thermalState),@"low_power_mode":@(NSProcessInfo.processInfo.lowPowerModeEnabled)};
}
static IOSurfaceRef surface_create(size_t bytes) {
    IOSurfaceRef s=IOSurfaceCreate((__bridge CFDictionaryRef)@{(id)kIOSurfaceWidth:@(bytes),(id)kIOSurfaceHeight:@1,(id)kIOSurfaceBytesPerElement:@1,(id)kIOSurfaceBytesPerRow:@(bytes),(id)kIOSurfaceAllocSize:@(bytes),(id)kIOSurfacePixelFormat:@0});
    require(s!=NULL,@"IOSurfaceCreate failed: run from normal macOS Terminal rather than the agent sandbox.");
    return s;
}
static void surface_write(IOSurfaceRef s, const float *src, int channels, int positions) {
    require(IOSurfaceLock(s,0,NULL)==kIOReturnSuccess,@"IOSurface input lock failed");
    _Float16 *p=IOSurfaceGetBaseAddress(s); int stride=(positions+31)/32*32;
    memset(p,0,IOSurfaceGetAllocSize(s));
    for(int c=0;c<channels;c++) for(int j=0;j<positions;j++) p[(size_t)c*stride+j]=(_Float16)src[(size_t)c*positions+j];
    require(IOSurfaceUnlock(s,0,NULL)==kIOReturnSuccess,@"IOSurface input unlock failed");
}
static void surface_read(IOSurfaceRef s, float *dst, int channels, int positions) {
    require(IOSurfaceLock(s,kIOSurfaceLockReadOnly,NULL)==kIOReturnSuccess,@"IOSurface output lock failed");
    if(dst) {
        _Float16 *p=IOSurfaceGetBaseAddress(s); int stride=(positions+31)/32*32;
        for(int c=0;c<channels;c++) for(int j=0;j<positions;j++) dst[(size_t)c*positions+j]=(float)p[(size_t)c*stride+j];
    }
    require(IOSurfaceUnlock(s,kIOSurfaceLockReadOnly,NULL)==kIOReturnSuccess,@"IOSurface output unlock failed");
}

@interface Program : NSObject {
@public
    id model;
    id request;
    IOSurfaceRef input;
    IOSurfaceRef output;
    NSString *directory;
    BOOL loaded;
}
- (void)evaluate;
@end
@implementation Program
- (void)evaluate {
    NSError *error=nil;
    BOOL ok=((BOOL(*)(id,SEL,unsigned int,id,id,NSError**))objc_msgSend)(model,@selector(evaluateWithQoS:options:request:error:),21,@{},request,&error);
    require(ok,[NSString stringWithFormat:@"ANE evaluation failed: %@",error]);
    // Includes host-visible completion, not just submission time.
    surface_read(output,NULL,0,0);
}
- (void)dealloc {
    if(loaded && model) {
        NSError *error=nil;
        ((BOOL(*)(id,SEL,unsigned int,NSError**))objc_msgSend)(model,@selector(unloadWithQoS:error:),21,&error);
    }
    if(input) CFRelease(input);
    if(output) CFRelease(output);
    if(directory) [[NSFileManager defaultManager] removeItemAtPath:directory error:nil];
}
@end

static NSData *make_blob(NSData *data, BOOL quantized) {
    NSMutableData *blob=[NSMutableData dataWithLength:128+data.length];
    uint8_t *p=blob.mutableBytes;
    // Core ML MILBlob v2: 64-byte storage header, 64-byte metadata,
    // then a 64-byte-aligned payload. Metadata describes byte size and
    // absolute payload offset; neither field encodes a bit-width marker.
    const uint32_t count=1, version=2, sentinel=0xDEADBEEF;
    const uint32_t dtype=quantized ? 4 : 1; // BlobDataType::Int8 / Float16.
    const uint64_t byteCount=data.length, payloadOffset=128;
    memcpy(p,&count,4); memcpy(p+4,&version,4);
    memcpy(p+64,&sentinel,4); memcpy(p+68,&dtype,4);
    memcpy(p+72,&byteCount,8); memcpy(p+80,&payloadOffset,8);
    memcpy(p+128,data.bytes,data.length);
    return blob;
}
static Program *compile_program(NSString *mil, NSDictionary *weights, IOSurfaceRef inSurface, IOSurfaceRef outSurface, NSString *artifactDir, int index, NSMutableDictionary *result) {
    NSData *text=[mil dataUsingEncoding:NSUTF8StringEncoding];
    Class D=NSClassFromString(@"_ANEInMemoryModelDescriptor"), M=NSClassFromString(@"_ANEInMemoryModel");
    require(D && M,@"ANE private model classes are unavailable");
    require([D respondsToSelector:@selector(modelWithMILText:weights:optionsPlist:)],@"MIL descriptor selector is unavailable");
    Program *p=[Program new];
    p->input=(IOSurfaceRef)CFRetain(inSurface); p->output=(IOSurfaceRef)CFRetain(outSurface);
    id desc=((id(*)(id,SEL,id,id,id))objc_msgSend)(D,@selector(modelWithMILText:weights:optionsPlist:),text,weights,nil);
    require(desc!=nil,@"MIL descriptor creation failed");
    p->model=((id(*)(id,SEL,id))objc_msgSend)(M,@selector(inMemoryModelWithDescriptor:),desc);
    require(p->model!=nil,@"In-memory model creation failed");
    id hex=((id(*)(id,SEL))objc_msgSend)(p->model,@selector(hexStringIdentifier));
    require([hex isKindOfClass:NSString.class],@"ANE model has no valid temporary identifier");
    p->directory=[NSTemporaryDirectory() stringByAppendingPathComponent:hex];
    NSFileManager *fm=NSFileManager.defaultManager;
    NSError *error=nil;
    require([fm createDirectoryAtPath:[p->directory stringByAppendingPathComponent:@"weights"] withIntermediateDirectories:YES attributes:nil error:&error],error.description);
    require([text writeToFile:[p->directory stringByAppendingPathComponent:@"model.mil"] options:0 error:&error],error.description);
    for(NSString *name in weights) {
        NSString *rel=[name substringFromIndex:[@"@model_path/" length]];
        require([weights[name][@"data"] writeToFile:[p->directory stringByAppendingPathComponent:rel] options:0 error:&error],error.description);
    }
    if(artifactDir) {
        [fm createDirectoryAtPath:artifactDir withIntermediateDirectories:YES attributes:nil error:nil];
        [text writeToFile:[artifactDir stringByAppendingPathComponent:[NSString stringWithFormat:@"graph_%02d.mil",index]] atomically:YES];
        NSString *gd=[artifactDir stringByAppendingPathComponent:[NSString stringWithFormat:@"graph_%02d",index]];
        [fm createDirectoryAtPath:[gd stringByAppendingPathComponent:@"weights"] withIntermediateDirectories:YES attributes:nil error:nil];
        [text writeToFile:[gd stringByAppendingPathComponent:@"model.mil"] atomically:YES];
        for(NSString *name in weights) {
            NSString *rel=[name substringFromIndex:[@"@model_path/" length]];
            [weights[name][@"data"] writeToFile:[gd stringByAppendingPathComponent:rel] atomically:YES];
        }
    }
    double t=now_ms();
    BOOL compiled=((BOOL(*)(id,SEL,unsigned int,id,NSError**))objc_msgSend)(p->model,@selector(compileWithQoS:options:error:),21,@{},&error);
    result[@"compile_ms"]=@([result[@"compile_ms"] doubleValue]+now_ms()-t);
    require(compiled,[NSString stringWithFormat:@"ANE compilation failed: %@",error]);
    error=nil; t=now_ms();
    p->loaded=((BOOL(*)(id,SEL,unsigned int,id,NSError**))objc_msgSend)(p->model,@selector(loadWithQoS:options:error:),21,@{},&error);
    result[@"load_ms"]=@([result[@"load_ms"] doubleValue]+now_ms()-t);
    require(p->loaded,[NSString stringWithFormat:@"ANE loading failed: %@",error]);
    Class A=NSClassFromString(@"_ANEIOSurfaceObject"), R=NSClassFromString(@"_ANERequest");
    require(A && R,@"ANE I/O classes are unavailable");
    id a=((id(*)(id,SEL,IOSurfaceRef))objc_msgSend)(A,@selector(objectWithIOSurface:),inSurface);
    id b=((id(*)(id,SEL,IOSurfaceRef))objc_msgSend)(A,@selector(objectWithIOSurface:),outSurface);
    require(a && b,@"ANE IOSurface wrapping failed");
    p->request=((id(*)(id,SEL,id,id,id,id,id,id,id))objc_msgSend)(R,@selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:),@[a],@[@0],@[b],@[@0],nil,nil,@0);
    require(p->request!=nil,@"ANE request creation failed");
    return p;
}

static NSString *make_mil(NSArray<NSData *> *weights, NSArray<NSNumber *> *scales, int start, int count, int channels, int hidden, int positions, NSString *precision, NSString *op, BOOL ffn, NSMutableDictionary *wdict) {
    int inputDim=(ffn && start%2) ? hidden : channels;
    NSMutableString *m=[NSMutableString stringWithFormat:@"program(1.3)\n[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, {\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, {\"coremltools-version\", \"9.0\"}})]\n{\nfunc main<ios18>(tensor<fp16, [1, %d, 1, %d]> x) {\n",inputDim,positions];
    [m appendString:@"tensor<int32, [2]> strides = const()[val = tensor<int32, [2]>([1, 1])];\n"
     @"tensor<int32, [2]> dilations = const()[val = tensor<int32, [2]>([1, 1])];\n"
     @"tensor<int32, [4]> padding = const()[val = tensor<int32, [4]>([0, 0, 0, 0])];\n"
     @"string pad_type = const()[val = string(\"valid\")];\n"
     @"int32 groups = const()[val = int32(1)];\n"
     @"bool no_transpose = const()[val = bool(false)];\n"
     @"fp16 a_scale = const()[val = fp16(0.00787353515625)];\n"
     @"string qtype = const()[val = string(\"int8\")];\n"];
    NSString *prev=@"x";
    for(int j=0;j<count;j++) {
        int layer=start+j;
        int inDim=(ffn && layer%2) ? hidden : channels;
        int outDim=(ffn && !(layer%2)) ? hidden : channels;
        BOOL quantized=![precision isEqualToString:@"fp16"];
        NSString *path=[NSString stringWithFormat:@"@model_path/weights/w%02d.bin",j];
        wdict[path]=@{@"offset":@0,@"data":make_blob(weights[layer],quantized)};
        NSString *shape=[op isEqualToString:@"matmul"] ? [NSString stringWithFormat:@"1, 1, %d, %d",outDim,inDim] : [NSString stringWithFormat:@"%d, %d, 1, 1",outDim,inDim];
        if(quantized) [m appendFormat:@"tensor<fp16, [%@]> w%d = constexpr_affine_dequantize()[quantized_data = tensor<int8, [%@]>(BLOBFILE(path = string(\"%@\"), offset = uint64(64))), scale = fp16(%.12g), zero_point = int8(0), axis = int32(0)];\n",shape,j,shape,path,scales[layer].doubleValue];
        else [m appendFormat:@"tensor<fp16, [%@]> w%d = const()[val = tensor<fp16, [%@]>(BLOBFILE(path = string(\"%@\"), offset = uint64(64)))];\n",shape,j,shape,path];
        if([op isEqualToString:@"matmul"]) {
            [m appendFormat:@"tensor<int32, [4]> si%d = const()[val = tensor<int32, [4]>([1, 1, %d, %d])];\n",j,inDim,positions];
            [m appendFormat:@"tensor<fp16, [1, 1, %d, %d]> xr%d = reshape(x = %@, shape = si%d);\n",inDim,positions,j,prev,j];
            [m appendFormat:@"tensor<fp16, [1, 1, %d, %d]> mm%d = matmul(x = w%d, y = xr%d, transpose_x = no_transpose, transpose_y = no_transpose);\n",outDim,positions,j,j,j];
            [m appendFormat:@"tensor<int32, [4]> so%d = const()[val = tensor<int32, [4]>([1, %d, 1, %d])];\n",j,outDim,positions];
            [m appendFormat:@"tensor<fp16, [1, %d, 1, %d]> c%d = reshape(x = mm%d, shape = so%d);\n",outDim,positions,j,j,j];
        } else {
            [m appendFormat:@"tensor<fp16, [1, %d, 1, %d]> c%d = conv(x = %@, weight = w%d, strides = strides, dilations = dilations, pad = padding, pad_type = pad_type, groups = groups);\n",outDim,positions,j,prev,j];
        }
        // tanh bounds the activations at every logical layer for all configurations.
        [m appendFormat:@"tensor<fp16, [1, %d, 1, %d]> a%d = tanh(x = c%d);\n",outDim,positions,j,j];
        prev=[NSString stringWithFormat:@"a%d",j];
        if([precision isEqualToString:@"w8a8"]) {
            [m appendFormat:@"tensor<int8, [1, %d, 1, %d]> q%d = quantize(input = %@, scale = a_scale, output_dtype = qtype);\n",outDim,positions,j,prev];
            [m appendFormat:@"tensor<fp16, [1, %d, 1, %d]> d%d = dequantize(input = q%d, scale = a_scale);\n",outDim,positions,j,j];
            prev=[NSString stringWithFormat:@"d%d",j];
        }
    }
    [m appendFormat:@"} -> (%@);\n}\n",prev]; return m;
}

static NSArray<NSData *> *make_weights(int channels,int hidden,int depth,uint64_t seed,BOOL reuse,BOOL ffn,NSString *precision,NSMutableArray<NSData *> *original,NSMutableArray<NSData *> *effective,NSMutableArray<NSNumber *> *scales) {
    NSMutableArray *encoded=[NSMutableArray array];
    for(int l=0;l<depth;l++) {
        int inDim=(ffn && l%2) ? hidden : channels;
        int outDim=(ffn && !(l%2)) ? hidden : channels;
        size_t count=(size_t)inDim*outDim;
        uint64_t layerSeed=seed + UINT64_C(104729)*(reuse ? (ffn ? l%2 : 0) : l);
        rngstate=layerSeed ? layerSeed : 1;
        NSMutableData *ref=[NSMutableData dataWithLength:count*sizeof(float)];
        float *w=ref.mutableBytes; float limit=sqrtf(3.0f/inDim), maxabs=0;
        for(size_t i=0;i<count;i++) { w[i]=uniform_signed()*limit; maxabs=fmaxf(maxabs,fabsf(w[i])); }
        float scale=fp16(maxabs/127.0f); require(scale>0,@"Invalid quantization scale");
        BOOL quantized=![precision isEqualToString:@"fp16"];
        NSMutableData *raw=[NSMutableData dataWithLength:count*(quantized ? 1 : 2)];
        NSMutableData *eff=[NSMutableData dataWithLength:count*sizeof(float)]; float *ew=eff.mutableBytes;
        for(size_t i=0;i<count;i++) {
            if(quantized) {
                int q=(int)fmaxf(-127,fminf(127,nearbyintf(w[i]/scale)));
                ((int8_t *)raw.mutableBytes)[i]=(int8_t)q; ew[i]=fp16(q*scale);
            } else { ((_Float16 *)raw.mutableBytes)[i]=(_Float16)w[i]; ew[i]=fp16(w[i]); }
        }
        [original addObject:ref]; [effective addObject:eff]; [scales addObject:@(scale)]; [encoded addObject:raw];
    }
    return encoded;
}
static NSData *make_input(int channels,int positions,uint64_t seed,int pattern) {
    rngstate=seed ? seed : 1;
    NSMutableData *data=[NSMutableData dataWithLength:(size_t)channels*positions*sizeof(float)]; float *p=data.mutableBytes;
    for(size_t i=0;i<(size_t)channels*positions;i++) {
        float v=pattern==1 ? 0 : pattern==2 ? ((i%17)-8.0f)/8.0f : pattern==3 ? ((i%2) ? 4.0f : -4.0f) : uniform_signed()*0.5f;
        p[i]=fp16(v);
    }
    return data;
}
static NSData *reference(NSArray<NSData *> *weights,NSData *input,int channels,int hidden,int positions,int depth,BOOL ffn,BOOL half,BOOL quantized) {
    NSMutableData *cur=[input mutableCopy];
    for(int l=0;l<depth;l++) {
        int inDim=(ffn && l%2) ? hidden : channels, outDim=(ffn && !(l%2)) ? hidden : channels;
        NSMutableData *next=[NSMutableData dataWithLength:(size_t)outDim*positions*sizeof(float)]; float *y=next.mutableBytes;
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,outDim,positions,inDim,1,weights[l].bytes,inDim,cur.bytes,positions,0,y,positions);
        for(size_t i=0;i<(size_t)outDim*positions;i++) {
            float x=half ? fp16(y[i]) : y[i]; x=tanhf(x); if(half)x=fp16(x);
            y[i]=quantized ? qdq(x,fp16(1.0f/127)) : x;
        }
        cur=next;
    }
    return cur;
}
static NSDictionary *errors(NSData *actual,NSData *expected) {
    require(actual.length==expected.length,@"Reference/output size mismatch");
    const float *a=actual.bytes,*e=expected.bytes; size_t n=actual.length/sizeof(float);
    double sq=0,base=0,ma=0; BOOL finite=YES;
    for(size_t i=0;i<n;i++) { finite &= isfinite(a[i]) && isfinite(e[i]); double diff=(double)a[i]-e[i]; sq+=diff*diff; base+=(double)e[i]*e[i]; ma=fmax(ma,fabs(diff)); }
    if(!finite)return @{@"finite":@NO,@"relative_l2":[NSNull null],@"max_abs": [NSNull null]};
    return @{@"finite":@YES,@"relative_l2":@(sqrt(sq)/fmax(sqrt(base),1e-8)),@"max_abs":@(ma),@"reference_l2":@(sqrt(base))};
}
static BOOL correct(NSDictionary *err) { return [err[@"finite"] boolValue] && [err[@"relative_l2"] doubleValue]<=0.03 && [err[@"max_abs"] doubleValue]<=0.02; }
static double median(NSArray<NSNumber *> *a) {
    NSArray *s=[a sortedArrayUsingSelector:@selector(compare:)]; NSUInteger n=s.count;
    return n%2 ? [s[n/2] doubleValue] : ([s[n/2-1] doubleValue]+[s[n/2] doubleValue])/2;
}
static NSDictionary *self_test(void) {
    require(qdq(0.5f,0.25f)==0.5f,@"Quantization identity failed");
    require(qdq(100,0.25f)==31.75f,@"Quantization positive clipping failed");
    require(qdq(-100,0.25f)==-32.0f,@"Quantization negative clipping failed");
    require(qdq(0.125f,0.25f)==0,@"Quantization ties-to-even failed");
    float eye[]={1,0,0,1}; float input[]={1,2,3,4};
    NSData *out=reference(@[[NSData dataWithBytes:eye length:sizeof(eye)]],[NSData dataWithBytes:input length:sizeof(input)],2,2,2,1,NO,NO,NO);
    const float *p=out.bytes;
    for(int i=0;i<4;i++) require(fabsf(p[i]-tanhf(input[i]))<1e-6,@"Reference orientation failed");
    float rectangular[]={1,2,3,4,5,6}; float source[]={-1,0.5f,0,1};
    float answers[]={-1,2.5f,-3,5.5f,-5,8.5f};
    NSData *rect=reference(@[[NSData dataWithBytes:rectangular length:sizeof(rectangular)]],[NSData dataWithBytes:source length:sizeof(source)],2,3,2,1,YES,NO,NO);
    const float *rp=rect.bytes;
    for(int i=0;i<6;i++)require(fabsf(rp[i]-tanhf(answers[i]))<1e-6,@"Rectangular GEMM orientation failed");
    for(int bits=0;bits<65536;bits+=13) { uint16_t raw=(uint16_t)bits; _Float16 h; memcpy(&h,&raw,2); if(isfinite((float)h))require(fp16((float)h)==(float)h,@"Half precision round-trip failed"); }
    for(int quantized=0;quantized<2;quantized++) {
        uint8_t payload[]={0x13,0x25,0x37,0x49,0x5b,0x6d,0x7f,0x01};
        NSData *bytes=[NSData dataWithBytes:payload length:sizeof(payload)];
        NSData *blob=make_blob(bytes,quantized); const uint8_t *bp=blob.bytes;
        uint32_t count=0,version=0,magic=0,dtype=0; uint64_t size=0,offset=0;
        memcpy(&count,bp,4); memcpy(&version,bp+4,4); memcpy(&magic,bp+64,4);
        memcpy(&dtype,bp+68,4); memcpy(&size,bp+72,8); memcpy(&offset,bp+80,8);
        require(count==1 && version==2 && magic==0xDEADBEEF && dtype==(quantized?4:1),@"MILBlob v2 metadata type mismatch");
        require(size==sizeof(payload) && offset==128 && blob.length==offset+size,@"MILBlob v2 size/offset mismatch");
        require(memcmp(bp+offset,payload,size)==0,@"MILBlob payload offset corrupts weights");
    }
    return @{@"status":@"ok",@"checks":@[@"quantizer_identity",@"signed_clipping",@"ties_to_even",@"reference_layout",@"rectangular_reference",@"fp16_roundtrip",@"fp16_blob_metadata",@"int8_blob_metadata"]};
}

int main(int argc,const char *argv[]) {
    @autoreleasepool {
        mach_timebase_info(&timebase); fesetround(FE_TONEAREST);
        if(argc==2 && strcmp(argv[1],"--self-test")==0) { @try { save_json(self_test(),nil); return 0; } @catch(NSException *e) { fprintf(stderr,"%s\n",e.reason.UTF8String); return 1; } }
        if(argc<3 || argc>4) { fprintf(stderr,"Usage: ane_bench config.json result.json [--reference-only]\n"); return 2; }
        BOOL cpu=argc==4 && strcmp(argv[3],"--reference-only")==0;
        NSString *configPath=@(argv[1]),*resultPath=@(argv[2]);
        NSMutableDictionary *result=[NSMutableDictionary dictionaryWithDictionary:@{@"schema_version":@1,@"status":@"failed",@"backend":cpu ? @"cpu_reference" : @"direct_ane",@"platform":platform(),@"timestamp_utc":[[NSISO8601DateFormatter new] stringFromDate:NSDate.date]}];
        NSString *stage=@"configuration";
        @try {
            NSError *error=nil; NSData *configData=[NSData dataWithContentsOfFile:configPath options:0 error:&error]; require(configData!=nil,error.description);
            NSDictionary *cfg=[NSJSONSerialization JSONObjectWithData:configData options:0 error:&error]; require([cfg isKindOfClass:NSDictionary.class],@"Configuration must be a JSON object"); result[@"config"]=cfg;
            int c=[cfg[@"channels"] intValue], positions=[cfg[@"positions"] intValue], depth=[cfg[@"depth"] intValue], group=[cfg[@"group"] intValue];
            int hidden=cfg[@"hidden"] ? [cfg[@"hidden"] intValue] : 2*c;
            uint64_t seed=[cfg[@"seed"] unsignedLongLongValue]; BOOL reuse=[cfg[@"reuse"] boolValue], ffn=[cfg[@"workload"] isEqual:@"ffn"];
            NSString *precision=cfg[@"precision"],*op=cfg[@"operator"] ?: @"conv";
            int warmups=cfg[@"warmups"] ? [cfg[@"warmups"] intValue] : 20, samples=cfg[@"samples"] ? [cfg[@"samples"] intValue] : 200;
            require(c>=32 && c<=8192 && positions>=1 && positions<=4096 && depth>=1 && depth<=64 && group>=1 && depth%group==0 && hidden>=32 && hidden<=16384 && (!ffn || depth%2==0),@"Dimensions/grouping out of supported range");
            require([@[@"fp16",@"w8a16",@"w8a8"] containsObject:precision],@"Unknown precision");
            require([@[@"conv",@"matmul"] containsObject:op],@"Unknown operator");
            require(samples>=1 && samples<=100000 && warmups>=0,@"Invalid repetition count");
            result[@"compile_ms"]=@0; result[@"load_ms"]=@0;
            result[@"thermal_start"]=@(NSProcessInfo.processInfo.thermalState);
            stage=@"weights"; double prepStart=now_ms();
            NSMutableArray *orig=[NSMutableArray array],*eff=[NSMutableArray array],*scales=[NSMutableArray array];
            NSArray *encoded=make_weights(c,hidden,depth,seed,reuse,ffn,precision,orig,eff,scales);
            NSData *input=make_input(c,positions,seed+12345,0);
            result[@"weight_preparation_ms"]=@(now_ms()-prepStart);
            double flops=0, weightBytes=0;
            for(int l=0;l<depth;l++) { int inDim=(ffn&&l%2)?hidden:c, outDim=(ffn&&!(l%2))?hidden:c; flops+=2.0*inDim*outDim*positions; weightBytes+=(double)inDim*outDim; }
            result[@"useful_operations"]=@(flops);
            result[@"weight_storage_bytes"]=@(weightBytes*([precision isEqual:@"fp16"]?2:1));
            result[@"activation_buffer_bytes"]=@((size_t)(ffn?hidden:c)*((positions+31)/32*32)*2);
            result[@"dispatches_per_workload"]=@(depth/group);
            result[@"operation_count_convention"]=@"two operations per multiply-accumulate; excludes tanh and quantization";
            NSMutableArray<Program *> *programs=[NSMutableArray array];
            if(!cpu) {
                stage=@"iosurface";
                IOSurfaceRef test=surface_create((size_t)c*((positions+31)/32*32)*2); CFRelease(test);
                stage=@"runtime";
                require(dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine",RTLD_NOW)!=NULL,@"ANE framework unavailable");
                Class DI=NSClassFromString(@"_ANEDeviceInfo");
                if(DI && [DI respondsToSelector:@selector(aneSubType)]) { id info=((id(*)(id,SEL))objc_msgSend)(DI,@selector(aneSubType)); result[@"ane_subtype"]=[info description]?:@"unavailable"; }
                stage=@"compile_load";
                IOSurfaceRef previous=surface_create((size_t)c*((positions+31)/32*32)*2);
                @try {
                    for(int start=0;start<depth;start+=group) {
                        int last=start+group-1; int outDim=(ffn && !(last%2))?hidden:c;
                        IOSurfaceRef next=surface_create((size_t)outDim*((positions+31)/32*32)*2);
                        @try {
                            NSMutableDictionary *wdict=[NSMutableDictionary dictionary];
                            NSString *mil=make_mil(encoded,scales,start,group,c,hidden,positions,precision,op,ffn,wdict);
                            Program *prog=compile_program(mil,wdict,previous,next,cfg[@"artifact_dir"],start/group,result);
                            [programs addObject:prog];
                        } @finally { CFRelease(next); }
                        CFRelease(previous); previous=(IOSurfaceRef)CFRetain(programs.lastObject->output);
                    }
                } @finally { CFRelease(previous); }
            }
            stage=@"validation";
            NSMutableArray *validations=[NSMutableArray array]; BOOL pass=YES; double maxError=0;
            for(int pattern=0;pattern<4;pattern++) {
                NSData *x=make_input(c,positions,seed+12345+(pattern==0?0:pattern*31),pattern);
                NSData *ideal=reference(orig,x,c,hidden,positions,depth,ffn,NO,NO);
                NSData *semantic=reference(eff,x,c,hidden,positions,depth,ffn,YES,[precision isEqual:@"w8a8"]);
                NSMutableData *actual=[NSMutableData dataWithLength:(size_t)c*positions*sizeof(float)];
                if(cpu) [actual setData:semantic];
                else {
                    surface_write(programs.firstObject->input,x.bytes,c,positions);
                    for(Program *p in programs)[p evaluate];
                    surface_read(programs.lastObject->output,actual.mutableBytes,c,positions);
                }
                NSDictionary *implementation=errors(actual,semantic),*approximation=errors(actual,ideal);
                if(cfg[@"artifact_dir"]) {
                    NSString *ad=cfg[@"artifact_dir"];
                    [actual writeToFile:[ad stringByAppendingPathComponent:[NSString stringWithFormat:@"pattern_%d_actual.f32",pattern]] atomically:YES];
                    [semantic writeToFile:[ad stringByAppendingPathComponent:[NSString stringWithFormat:@"pattern_%d_semantic.f32",pattern]] atomically:YES];
                    [ideal writeToFile:[ad stringByAppendingPathComponent:[NSString stringWithFormat:@"pattern_%d_fp32.f32",pattern]] atomically:YES];
                    [x writeToFile:[ad stringByAppendingPathComponent:[NSString stringWithFormat:@"pattern_%d_input.f32",pattern]] atomically:YES];
                }
                pass &= correct(implementation) && [approximation[@"finite"] boolValue];
                if([approximation[@"finite"] boolValue]) maxError=fmax(maxError,[approximation[@"relative_l2"] doubleValue]);
                [validations addObject:@{@"pattern":@[@"bounded_random",@"zeros",@"signed_ramp",@"large_signed"][pattern],@"implementation_error":implementation,@"reference_error":approximation}];
            }
            result[@"validation"]=validations; result[@"correctness_pass"]=@(pass); result[@"max_relative_l2_error"]=@(maxError);
            require(pass,@"Hardware output does not match the numerical semantics within declared tolerances; timings rejected");
            if(cpu) { result[@"status"]=@"reference_only"; result[@"stage"]=@"complete"; save_json(result,resultPath); return 0; }
            stage=@"warmup"; surface_write(programs.firstObject->input,input.bytes,c,positions);
            for(int i=0;i<warmups;i++) for(Program *p in programs)[p evaluate];
            NSMutableArray *kernel=[NSMutableArray arrayWithCapacity:samples],*end=[NSMutableArray arrayWithCapacity:samples];
            NSMutableData *output=[NSMutableData dataWithLength:(size_t)c*positions*sizeof(float)];
            stage=@"measurement";
            // Paired, alternating order reduces systematic drift between timing boundaries.
            for(int i=0;i<samples;i++) {
                for(int j=0;j<2;j++) {
                    BOOL e2e=((i+j)%2)==1;
                    double t=now_ms();
                    if(e2e)surface_write(programs.firstObject->input,input.bytes,c,positions);
                    for(Program *p in programs)[p evaluate];
                    if(e2e)surface_read(programs.lastObject->output,output.mutableBytes,c,positions);
                    double dt=now_ms()-t;
                    require(isfinite(dt) && dt>0,@"Invalid duration"); [(e2e?end:kernel) addObject:@(dt)];
                }
            }
            // Verify the final observed output too, not only the premeasurement pass.
            NSData *expected=reference(eff,input,c,hidden,positions,depth,ffn,YES,[precision isEqual:@"w8a8"]);
            surface_read(programs.lastObject->output,output.mutableBytes,c,positions);
            result[@"post_measurement_error"]=errors(output,expected);
            require(correct(result[@"post_measurement_error"]),@"Output changed during timing; timings rejected");
            result[@"kernel_samples_ms"]=kernel; result[@"end_to_end_samples_ms"]=end;
            result[@"median_kernel_ms"]=@(median(kernel)); result[@"median_end_to_end_ms"]=@(median(end));
            result[@"useful_tops"]=@(flops/([result[@"median_kernel_ms"] doubleValue]*1e9));
            result[@"thermal_end"]=@(NSProcessInfo.processInfo.thermalState);
            result[@"status"]=@"ok"; result[@"stage"]=@"complete";
            [programs removeAllObjects]; save_json(result,resultPath); return 0;
        } @catch(NSException *e) {
            result[@"status"]=@"failed"; result[@"stage"]=stage; result[@"error"]=e.reason?:e.name;
            result[@"thermal_end"]=@(NSProcessInfo.processInfo.thermalState);
            save_json(result,resultPath); fprintf(stderr,"%s: %s\n",stage.UTF8String,e.reason.UTF8String); return 1;
        }
    }
}

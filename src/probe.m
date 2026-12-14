#import <Foundation/Foundation.h>
#import <objc/runtime.h>
#import <objc/message.h>
#import <IOSurface/IOSurface.h>
#import <dlfcn.h>
#import <sys/sysctl.h>

int main(void) {
    @autoreleasepool {
        NSMutableDictionary *report = [NSMutableDictionary dictionary];
        report[@"os"] = NSProcessInfo.processInfo.operatingSystemVersionString;
        report[@"physical_memory_bytes"] = @(NSProcessInfo.processInfo.physicalMemory);
        report[@"processor_count"] = @(NSProcessInfo.processInfo.processorCount);
        char chip[256] = {0}; size_t chiplen = sizeof(chip);
        report[@"chip"] = sysctlbyname("machdep.cpu.brand_string", chip, &chiplen, NULL, 0) == 0 ? @(chip) : @"unavailable_in_process";
        void *framework = dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW);
        report[@"framework_loaded"] = @(framework != NULL);
        if (!framework) report[@"framework_error"] = @(dlerror());
        NSMutableDictionary *classes = [NSMutableDictionary dictionary];
        for (NSString *name in @[@"_ANEInMemoryModelDescriptor", @"_ANEInMemoryModel", @"_ANERequest", @"_ANEIOSurfaceObject", @"_ANEDeviceInfo"]) {
            Class cls = NSClassFromString(name);
            NSMutableDictionary *item = [NSMutableDictionary dictionaryWithObject:@(cls != Nil) forKey:@"available"];
            if (cls) {
                for (int meta = 0; meta < 2; meta++) {
                    unsigned int count = 0;
                    Method *methods = class_copyMethodList(meta ? object_getClass(cls) : cls, &count);
                    NSMutableArray *names = [NSMutableArray array];
                    for (unsigned int i = 0; i < count; i++) [names addObject:NSStringFromSelector(method_getName(methods[i]))];
                    free(methods);
                    item[meta ? @"class_methods" : @"instance_methods"] = names;
                }
            }
            classes[name] = item;
        }
        report[@"classes"] = classes;
        IOSurfaceRef surface = IOSurfaceCreate((__bridge CFDictionaryRef)@{(id)kIOSurfaceWidth:@4096, (id)kIOSurfaceHeight:@1, (id)kIOSurfaceBytesPerElement:@1, (id)kIOSurfaceBytesPerRow:@4096, (id)kIOSurfaceAllocSize:@4096});
        report[@"iosurface_created"] = @(surface != NULL);
        if (surface) CFRelease(surface);
        NSData *data = [NSJSONSerialization dataWithJSONObject:report options:NSJSONWritingPrettyPrinted error:nil];
        fwrite(data.bytes, 1, data.length, stdout); fputc('\n', stdout);
        return framework && surface ? 0 : 2;
    }
}

#include <stdlib.h>
#include <string.h>
// Run the compiler in a network-free VM. Only a disposable output file is
// writable.
#import <Foundation/Foundation.h>
#import <Virtualization/Virtualization.h>

static VZVirtualMachine *vm;
static void fail(NSString *message, NSError *error) {
  fprintf(stderr, "%s: %s\n", message.UTF8String,
          error.localizedDescription.UTF8String ?: "failed");
  exit(1);
}
@interface Observer : NSObject <VZVirtualMachineDelegate>
@end
@implementation Observer
- (void)guestDidStopVirtualMachine:(VZVirtualMachine *)machine {
  exit(0);
}
- (void)virtualMachine:(VZVirtualMachine *)machine
      didStopWithError:(NSError *)error {
  fail(@"Guest stopped", error);
}
@end
static Observer *observer;
static NSURL *localFile(const char *path) {
  return [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
}
int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc != 5) {
      fprintf(stderr,
              "usage: compiler-vm linux initramfs output.img console.log\n");
      return 2;
    }
    if (![VZVirtualMachine isSupported])
      fail(@"Hardware virtualization unavailable", nil);
    NSError *error = nil;
    VZVirtualMachineConfiguration *config = [VZVirtualMachineConfiguration new];
    config.CPUCount = 2;
    // COMPILER_VM_MEMORY_MB raises guest RAM for large PTX (ptxas on ATen's
    // sort/scan kernels needs several GiB). The 1.5 GiB default is unchanged.
    unsigned long long mb = 1536;
    const char *env = getenv("COMPILER_VM_MEMORY_MB");
    if (env && *env) {
      char *end = NULL;
      unsigned long long v = strtoull(env, &end, 10);
      if (*end || v < 1024 || v > 12288) {
        fprintf(stderr, "COMPILER_VM_MEMORY_MB must be 1024-12288\n");
        return 2;
      }
      mb = v;
    }
    config.memorySize = mb << 20;
    VZLinuxBootLoader *loader =
        [[VZLinuxBootLoader alloc] initWithKernelURL:localFile(argv[1])];
    loader.initialRamdiskURL = localFile(argv[2]);
    loader.commandLine = @"console=hvc0 panic=-1 quiet loglevel=3 rdinit=/init";
    config.bootLoader = loader;
    VZDiskImageStorageDeviceAttachment *disk =
        [[VZDiskImageStorageDeviceAttachment alloc]
            initWithURL:localFile(argv[3])
               readOnly:NO
                  error:&error];
    if (!disk)
      fail(@"Output file", error);
    config.storageDevices =
        @[ [[VZVirtioBlockDeviceConfiguration alloc] initWithAttachment:disk] ];
    VZVirtioConsoleDeviceSerialPortConfiguration *port =
        [[VZVirtioConsoleDeviceSerialPortConfiguration alloc] init];
    port.attachment =
        [[VZFileSerialPortAttachment alloc] initWithURL:localFile(argv[4])
                                                 append:NO
                                                  error:&error];
    if (!port.attachment)
      fail(@"Console", error);
    // COMPILER_VM_SERVE=1: a second console (/dev/hvc1 in the guest) joined to
    // this process's stdin and stdout, the only channel a long-lived compiler
    // guest has (ptxasd.py). Still no network and no host files.
    const char *serve = getenv("COMPILER_VM_SERVE");
    if (serve && !strcmp(serve, "1")) {
      VZVirtioConsoleDeviceSerialPortConfiguration *pipe =
          [[VZVirtioConsoleDeviceSerialPortConfiguration alloc] init];
      pipe.attachment = [[VZFileHandleSerialPortAttachment alloc]
          initWithFileHandleForReading:[NSFileHandle fileHandleWithStandardInput]
                  fileHandleForWriting:[NSFileHandle fileHandleWithStandardOutput]];
      config.serialPorts = @[ port, pipe ];
    } else {
      config.serialPorts = @[ port ];
    }
    config.entropyDevices =
        @[ [[VZVirtioEntropyDeviceConfiguration alloc] init] ];
    if (![config validateWithError:&error])
      fail(@"Invalid virtual machine", error);
    observer = [Observer new];
    vm = [[VZVirtualMachine alloc] initWithConfiguration:config];
    vm.delegate = observer;
    [vm startWithCompletionHandler:^(NSError *failure) {
      if (failure)
        fail(@"Guest boot", failure);
    }];
  }
  dispatch_main();
}

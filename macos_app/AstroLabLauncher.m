// Native Apple Silicon Cocoa + WKWebView Desktop Launcher for AstroLab v10.0
// Compiles to a genuine signed arm64 Mach-O binary:
//   clang -arch arm64 -O2 -fobjc-arc -framework Cocoa -framework WebKit macos_app/AstroLabLauncher.m -o Contents/MacOS/AstroLab

#import <Cocoa/Cocoa.h>
#import <WebKit/WebKit.h>
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

static int findFreeLocalPort(void) {
    for (int preferred = 8766; preferred < 8790; preferred++) {
        int fd = socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) continue;
        int yes = 1;
        setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
        struct sockaddr_in addr;
        memset(&addr, 0, sizeof(addr));
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port = htons((uint16_t)preferred);
        if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) == 0) {
            close(fd);
            return preferred;
        }
        close(fd);
    }
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    bind(fd, (struct sockaddr *)&addr, sizeof(addr));
    socklen_t len = sizeof(addr);
    getsockname(fd, (struct sockaddr *)&addr, &len);
    int p = ntohs(addr.sin_port);
    close(fd);
    return p > 0 ? p : 8766;
}

static NSString *resolvePythonExecutable(NSString *resDir, NSMutableDictionary<NSString *, NSString *> *envOut) {
    NSFileManager *fm = [NSFileManager defaultManager];
    NSString *appRoot = [resDir stringByAppendingPathComponent:@"app"];
    NSString *bundledRtHome = [resDir stringByAppendingPathComponent:@"python_runtime"];
    NSString *bundledRtPy = [bundledRtHome stringByAppendingPathComponent:@"bin/python3"];
    NSString *bundledSite = [bundledRtHome stringByAppendingPathComponent:@"lib/python3.12/site-packages"];

    envOut[@"PYTHONDONTWRITEBYTECODE"] = @"1";
    envOut[@"PYTHONNOUSERSITE"] = @"1";
    NSString *numbaCache = [NSTemporaryDirectory() stringByAppendingPathComponent:@"astrolab_numba_cache"];
    [fm createDirectoryAtPath:numbaCache withIntermediateDirectories:YES attributes:nil error:nil];
    envOut[@"NUMBA_CACHE_DIR"] = numbaCache;

    // 1. Embedded self-contained runtime inside Contents/Resources/python_runtime
    if ([fm isExecutableFileAtPath:bundledRtPy] && [fm fileExistsAtPath:[bundledRtHome stringByAppendingPathComponent:@"lib/python3.12"]]) {
        envOut[@"PYTHONHOME"] = bundledRtHome;
        envOut[@"PYTHONPATH"] = [fm fileExistsAtPath:bundledSite]
            ? [NSString stringWithFormat:@"%@:%@", appRoot, bundledSite]
            : appRoot;
        return bundledRtPy;
    }

    // 2. Fallback to developer .venv if running lightweight dev bundle
    NSString *venvHintFile = [resDir stringByAppendingPathComponent:@"venv_python_path.txt"];
    if ([fm fileExistsAtPath:venvHintFile]) {
        NSString *hint = [[NSString stringWithContentsOfFile:venvHintFile encoding:NSUTF8StringEncoding error:nil]
            stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
        if (hint.length > 0 && [fm isExecutableFileAtPath:hint]) {
            envOut[@"PYTHONPATH"] = appRoot;
            return hint;
        }
    }

    // 3. Fallback to system / Homebrew / Conda Python 3
    NSArray<NSString *> *candidates = @[
        @"/opt/homebrew/Caskroom/miniconda/base/bin/python3",
        @"/opt/homebrew/bin/python3.12",
        @"/opt/homebrew/bin/python3",
        @"/usr/local/bin/python3",
        @"/usr/bin/python3"
    ];
    for (NSString *cand in candidates) {
        if ([fm isExecutableFileAtPath:cand]) {
            envOut[@"PYTHONPATH"] = [fm fileExistsAtPath:bundledSite]
                ? [NSString stringWithFormat:@"%@:%@", appRoot, bundledSite]
                : appRoot;
            return cand;
        }
    }
    envOut[@"PYTHONPATH"] = appRoot;
    return @"/usr/bin/python3";
}

@interface AstroLabAppDelegate : NSObject <NSApplicationDelegate, WKUIDelegate, WKNavigationDelegate, WKDownloadDelegate>
@property(strong) NSWindow *window;
@property(strong) WKWebView *webView;
@property(strong) NSTextField *statusLabel;
@property(strong) NSTask *serverTask;
@property(assign) int serverPort;
@property(assign) BOOL serverReady;
@property(strong) NSMutableArray<NSString *> *pendingFiles;
@property(strong) NSMutableDictionary<NSValue *, NSDictionary<NSString *, id> *> *pendingDownloads;
@end

@implementation AstroLabAppDelegate

- (instancetype)init {
    if ((self = [super init])) {
        _pendingFiles = [NSMutableArray array];
        _pendingDownloads = [NSMutableDictionary dictionary];
    }
    return self;
}

- (NSString *)appShortVersion {
    NSString *ver = [[NSBundle mainBundle] objectForInfoDictionaryKey:@"CFBundleShortVersionString"];
    return (ver && ver.length > 0) ? ver : @"11.6";
}

- (void)dispatchFrontendCommand:(NSString *)cmd {
    if (!cmd || cmd.length == 0 || !self.webView) return;
    NSData *json = [NSJSONSerialization dataWithJSONObject:@[cmd] options:0 error:nil];
    NSString *arr = json ? [[NSString alloc] initWithData:json encoding:NSUTF8StringEncoding] : @"[\"\"]";
    NSString *js = [NSString stringWithFormat:@"if (window.__astrolabDispatchCommand) { window.__astrolabDispatchCommand((%@)[0]); }", arr];
    [self.webView evaluateJavaScript:js completionHandler:nil];
}

- (void)menuDispatchCommand:(NSMenuItem *)sender {
    if ([sender.representedObject isKindOfClass:[NSString class]]) {
        [self dispatchFrontendCommand:(NSString *)sender.representedObject];
    }
}

- (NSMenuItem *)makeDispatchMenuItem:(NSString *)title command:(NSString *)cmd key:(NSString *)key modifiers:(NSEventModifierFlags)mods {
    NSMenuItem *item = [[NSMenuItem alloc] initWithTitle:title action:@selector(menuDispatchCommand:) keyEquivalent:key ?: @""];
    item.target = self;
    item.representedObject = cmd;
    if (mods != 0) item.keyEquivalentModifierMask = mods;
    return item;
}

- (void)setupMenus {
    NSMenu *menubar = [[NSMenu alloc] init];
    NSMenuItem *appMenuItem = [[NSMenuItem alloc] init];
    [menubar addItem:appMenuItem];

    NSMenu *appMenu = [[NSMenu alloc] init];
    [appMenu addItemWithTitle:@"在系统浏览器中打开工作台" action:@selector(openInExternalBrowser:) keyEquivalent:@"b"];
    [appMenu addItem:[NSMenuItem separatorItem]];
    [appMenu addItemWithTitle:@"退出 AstroLab" action:@selector(terminate:) keyEquivalent:@"q"];
    [appMenuItem setSubmenu:appMenu];

    NSMenuItem *fileMenuItem = [[NSMenuItem alloc] init];
    [menubar addItem:fileMenuItem];
    NSMenu *fileMenu = [[NSMenu alloc] initWithTitle:@"文件"];
    [fileMenu addItemWithTitle:@"打开天文图像 / RAW…" action:@selector(openDocumentDialog:) keyEquivalent:@"o"];
    [fileMenu addItem:[self makeDispatchMenuItem:@"保存工程" command:@"save-project" key:@"s" modifiers:NSEventModifierFlagCommand]];
    [fileMenu addItem:[self makeDispatchMenuItem:@"导出图像…" command:@"export" key:@"e" modifiers:NSEventModifierFlagCommand]];
    [fileMenu addItem:[NSMenuItem separatorItem]];
    [fileMenu addItemWithTitle:@"重新加载界面" action:@selector(reloadWebView:) keyEquivalent:@"r"];
    [fileMenuItem setSubmenu:fileMenu];

    NSMenuItem *editMenuItem = [[NSMenuItem alloc] init];
    [menubar addItem:editMenuItem];
    NSMenu *editMenu = [[NSMenu alloc] initWithTitle:@"编辑"];
    [editMenu addItem:[self makeDispatchMenuItem:@"撤销" command:@"undo" key:@"z" modifiers:NSEventModifierFlagCommand]];
    [editMenu addItem:[self makeDispatchMenuItem:@"重做" command:@"redo" key:@"z" modifiers:(NSEventModifierFlagCommand | NSEventModifierFlagShift)]];
    [editMenu addItem:[NSMenuItem separatorItem]];
    [editMenu addItemWithTitle:@"剪切" action:@selector(cut:) keyEquivalent:@"x"];
    [editMenu addItemWithTitle:@"拷贝" action:@selector(copy:) keyEquivalent:@"c"];
    [editMenu addItemWithTitle:@"粘贴" action:@selector(paste:) keyEquivalent:@"v"];
    [editMenu addItemWithTitle:@"全选" action:@selector(selectAll:) keyEquivalent:@"a"];
    [editMenu addItem:[NSMenuItem separatorItem]];
    [editMenu addItem:[self makeDispatchMenuItem:@"命令面板…" command:@"command-palette" key:@"k" modifiers:NSEventModifierFlagCommand]];
    [editMenuItem setSubmenu:editMenu];

    NSMenuItem *viewMenuItem = [[NSMenuItem alloc] init];
    [menubar addItem:viewMenuItem];
    NSMenu *viewMenu = [[NSMenu alloc] initWithTitle:@"视图"];
    [viewMenu addItem:[self makeDispatchMenuItem:@"适应窗口" command:@"zoom-fit" key:@"0" modifiers:NSEventModifierFlagCommand]];
    [viewMenu addItem:[self makeDispatchMenuItem:@"原始像素 1:1" command:@"zoom-100" key:@"1" modifiers:NSEventModifierFlagCommand]];
    [viewMenu addItem:[self makeDispatchMenuItem:@"切换 STF 预览" command:@"toggle-stf" key:@"" modifiers:0]];
    [viewMenu addItem:[self makeDispatchMenuItem:@"切换引导高对比模式" command:@"toggle-guided-mode" key:@"" modifiers:0]];
    [viewMenu addItem:[NSMenuItem separatorItem]];
    [viewMenu addItem:[self makeDispatchMenuItem:@"取消当前后台任务" command:@"cancel-job" key:@"" modifiers:0]];
    [viewMenuItem setSubmenu:viewMenu];

    [NSApp setMainMenu:menubar];
}

- (void)applicationDidFinishLaunching:(NSNotification *)notification {
    [self setupMenus];
    NSString *ver = [self appShortVersion];

    NSRect frame = NSMakeRect(0, 0, 1440, 900);
    NSUInteger style = NSWindowStyleMaskTitled | NSWindowStyleMaskClosable | NSWindowStyleMaskMiniaturizable | NSWindowStyleMaskResizable;
    self.window = [[NSWindow alloc] initWithContentRect:frame styleMask:style backing:NSBackingStoreBuffered defer:NO];
    self.window.title = [NSString stringWithFormat:@"AstroLab Studio v%@ — 32-bit Apple Silicon Darkroom", ver];
    self.window.minSize = NSMakeSize(1280, 800);
    self.window.appearance = [NSAppearance appearanceNamed:NSAppearanceNameDarkAqua];
    self.window.backgroundColor = [NSColor colorWithSRGBRed:0.055 green:0.063 blue:0.082 alpha:1.0];
    [self.window center];

    WKWebViewConfiguration *cfg = [[WKWebViewConfiguration alloc] init];
    [cfg.preferences setValue:@YES forKey:@"developerExtrasEnabled"];
    self.webView = [[WKWebView alloc] initWithFrame:self.window.contentView.bounds configuration:cfg];
    self.webView.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
    self.webView.UIDelegate = self;
    self.webView.navigationDelegate = self;
    self.webView.accessibilityIdentifier = @"astrolab.studio.webview";
    self.webView.accessibilityLabel = @"AstroLab Studio";
    [self.webView setValue:@NO forKey:@"drawsBackground"];
    [self.window.contentView addSubview:self.webView];

    self.statusLabel = [NSTextField labelWithString:[NSString stringWithFormat:@"正在启动 AstroLab %@ (Apple Silicon 32-bit 浮点暗房引擎)…", ver]];
    self.statusLabel.textColor = [NSColor colorWithSRGBRed:0.91 green:0.71 blue:0.30 alpha:1.0];
    self.statusLabel.font = [NSFont systemFontOfSize:15 weight:NSFontWeightMedium];
    self.statusLabel.alignment = NSTextAlignmentCenter;
    self.statusLabel.frame = NSMakeRect(200, 430, 1040, 36);
    self.statusLabel.autoresizingMask = NSViewMinXMargin | NSViewMaxXMargin | NSViewMinYMargin | NSViewMaxYMargin;
    [self.window.contentView addSubview:self.statusLabel];

    [self.window makeKeyAndOrderFront:nil];
    [NSApp activateIgnoringOtherApps:YES];

    [self startBackendServer];
}

- (void)startBackendServer {
    self.serverPort = findFreeLocalPort();
    NSString *resDir = [[NSBundle mainBundle] resourcePath];
    NSString *appRoot = [resDir stringByAppendingPathComponent:@"app"];
    NSString *entryPy = [appRoot stringByAppendingPathComponent:@"macos_app/astro_app_entry.py"];

    NSString *appSupport = [[NSSearchPathForDirectoriesInDomains(NSApplicationSupportDirectory, NSUserDomainMask, YES) firstObject]
        stringByAppendingPathComponent:@"AstroLab"];
    NSString *logDir = [[NSSearchPathForDirectoriesInDomains(NSLibraryDirectory, NSUserDomainMask, YES) firstObject]
        stringByAppendingPathComponent:@"Logs/AstroLab"];
    NSFileManager *fm = [NSFileManager defaultManager];
    [fm createDirectoryAtPath:appSupport withIntermediateDirectories:YES attributes:nil error:nil];
    [fm createDirectoryAtPath:logDir withIntermediateDirectories:YES attributes:nil error:nil];

    NSMutableDictionary<NSString *, NSString *> *env = [NSMutableDictionary dictionaryWithDictionary:[[NSProcessInfo processInfo] environment]];
    NSString *pyExec = resolvePythonExecutable(resDir, env);
    env[@"ASTROLAB_USER_DATA_DIR"] = appSupport;
    env[@"ASTROLAB_SWAP_DIR"] = [NSTemporaryDirectory() stringByAppendingPathComponent:@"astrolab_mmap_swap"];
    [env removeObjectForKey:@"VIRTUAL_ENV"];

    NSString *logPath = [logDir stringByAppendingPathComponent:@"server.log"];
    [@"" writeToFile:logPath atomically:YES encoding:NSUTF8StringEncoding error:nil];
    NSFileHandle *logHandle = [NSFileHandle fileHandleForWritingAtPath:logPath];

    NSTask *task = [[NSTask alloc] init];
    task.executableURL = [NSURL fileURLWithPath:pyExec];
    task.currentDirectoryURL = [NSURL fileURLWithPath:appSupport];
    task.environment = env;
    task.arguments = @[ entryPy, @"--server-only", @"--port", [NSString stringWithFormat:@"%d", self.serverPort] ];
    if (logHandle) {
        task.standardOutput = logHandle;
        task.standardError = logHandle;
    }

    NSError *launchErr = nil;
    if (![task launchAndReturnError:&launchErr]) {
        self.statusLabel.stringValue = [NSString stringWithFormat:@"启动后端失败: %@", launchErr.localizedDescription];
        return;
    }
    self.serverTask = task;
    [self pollBackendHealthWithAttempt:0 logPath:logPath];
}

- (void)pollBackendHealthWithAttempt:(int)attempt logPath:(NSString *)logPath {
    if (self.serverTask && !self.serverTask.isRunning) {
        NSString *errLog = [NSString stringWithContentsOfFile:logPath encoding:NSUTF8StringEncoding error:nil] ?: @"未知错误";
        if (errLog.length > 500) errLog = [errLog substringFromIndex:errLog.length - 500];
        self.statusLabel.stringValue = [NSString stringWithFormat:@"引擎退出，日志摘要:\n%@", errLog];
        return;
    }

    NSURL *healthURL = [NSURL URLWithString:[NSString stringWithFormat:@"http://127.0.0.1:%d/api/health", self.serverPort]];
    NSURLSessionDataTask *probe = [[NSURLSession sharedSession]
          dataTaskWithURL:healthURL
        completionHandler:^(NSData *data, NSURLResponse *resp, NSError *err) {
            NSHTTPURLResponse *http = (NSHTTPURLResponse *)resp;
            if (!err && http.statusCode == 200) {
                dispatch_async(dispatch_get_main_queue(), ^{
                    self.serverReady = YES;
                    [self.statusLabel removeFromSuperview];
                    NSURL *studioURL = [NSURL URLWithString:[NSString stringWithFormat:@"http://127.0.0.1:%d/", self.serverPort]];
                    [self.webView loadRequest:[NSURLRequest requestWithURL:studioURL]];
                    [self flushPendingOpenFiles];
                });
            } else if (attempt < 80) {
                dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(100 * NSEC_PER_MSEC)), dispatch_get_main_queue(), ^{
                    [self pollBackendHealthWithAttempt:attempt + 1 logPath:logPath];
                });
            } else {
                dispatch_async(dispatch_get_main_queue(), ^{
                    self.statusLabel.stringValue = @"等待本地服务超时，请查看 ~/Library/Logs/AstroLab/server.log";
                });
            }
        }];
    [probe resume];
}

- (void)postOpenLocalFile:(NSString *)filePath {
    NSURL *apiURL = [NSURL URLWithString:[NSString stringWithFormat:@"http://127.0.0.1:%d/api/documents/open-local", self.serverPort]];
    NSMutableURLRequest *req = [NSMutableURLRequest requestWithURL:apiURL];
    req.HTTPMethod = @"POST";
    [req setValue:@"application/json" forHTTPHeaderField:@"Content-Type"];
    NSData *body = [NSJSONSerialization dataWithJSONObject:@{@"path": filePath} options:0 error:nil];
    req.HTTPBody = body;
    [[[NSURLSession sharedSession] dataTaskWithRequest:req completionHandler:^(NSData *d, NSURLResponse *r, NSError *e) {
        NSHTTPURLResponse *http = (NSHTTPURLResponse *)r;
        dispatch_async(dispatch_get_main_queue(), ^{
            if (!e && http && http.statusCode >= 200 && http.statusCode < 300) {
                NSString *newDocId = nil;
                if (d) {
                    id obj = [NSJSONSerialization JSONObjectWithData:d options:0 error:nil];
                    if ([obj isKindOfClass:[NSDictionary class]]) {
                        id docDict = obj[@"document"];
                        if ([docDict isKindOfClass:[NSDictionary class]] && [docDict[@"id"] isKindOfClass:[NSString class]]) {
                            newDocId = docDict[@"id"];
                        }
                    }
                }
                NSString *js = @"window.__astrolabRefreshWorkspace ? window.__astrolabRefreshWorkspace(true) : location.reload();";
                if (newDocId.length > 0) {
                    NSData *idJson = [NSJSONSerialization dataWithJSONObject:@[newDocId] options:0 error:nil];
                    NSString *idArr = idJson ? [[NSString alloc] initWithData:idJson encoding:NSUTF8StringEncoding] : @"[null]";
                    js = [NSString stringWithFormat:@"window.__astrolabRefreshWorkspace ? window.__astrolabRefreshWorkspace(true, (%@)[0]) : location.reload();", idArr];
                }
                [self.webView evaluateJavaScript:js completionHandler:nil];
            } else {
                NSString *msg = e ? e.localizedDescription : [NSString stringWithFormat:@"HTTP %ld", (long)(http ? http.statusCode : 0)];
                NSAlert *alert = [[NSAlert alloc] init];
                alert.alertStyle = NSAlertStyleWarning;
                alert.messageText = @"打开文件失败";
                alert.informativeText = [NSString stringWithFormat:@"无法加载 %@ (%@)", filePath.lastPathComponent, msg];
                [alert runModal];
            }
        });
    }] resume];
}

- (void)flushPendingOpenFiles {
    if (!self.serverReady || self.pendingFiles.count == 0) return;
    NSArray<NSString *> *items = [self.pendingFiles copy];
    [self.pendingFiles removeAllObjects];
    for (NSString *fp in items) {
        [self postOpenLocalFile:fp];
    }
}

- (void)application:(NSApplication *)sender openFiles:(NSArray<NSString *> *)filenames {
    [self.pendingFiles addObjectsFromArray:filenames];
    [self flushPendingOpenFiles];
    [sender replyToOpenOrPrint:NSApplicationDelegateReplySuccess];
}

- (void)openDocumentDialog:(id)sender {
    NSOpenPanel *panel = [NSOpenPanel openPanel];
    panel.canChooseFiles = YES;
    panel.canChooseDirectories = NO;
    panel.allowsMultipleSelection = YES;
    if ([panel runModal] == NSModalResponseOK) {
        for (NSURL *u in panel.URLs) {
            if (u.isFileURL) [self postOpenLocalFile:u.path];
        }
    }
}

- (void)openInExternalBrowser:(id)sender {
    if (self.serverPort > 0) {
        NSURL *u = [NSURL URLWithString:[NSString stringWithFormat:@"http://127.0.0.1:%d/", self.serverPort]];
        [[NSWorkspace sharedWorkspace] openURL:u];
    }
}

- (void)reloadWebView:(id)sender {
    [self.webView reload];
}

// Native WKUIDelegate support for confirm/alert/file inputs inside WebGL2 Studio!
- (void)webView:(WKWebView *)webView
    runJavaScriptAlertPanelWithMessage:(NSString *)message
                      initiatedByFrame:(WKFrameInfo *)frame
                     completionHandler:(void (^)(void))completionHandler {
    NSAlert *alert = [[NSAlert alloc] init];
    alert.alertStyle = NSAlertStyleInformational;
    alert.messageText = @"AstroLab 提示";
    alert.informativeText = message ?: @"";
    [alert addButtonWithTitle:@"确定"];
    [alert runModal];
    completionHandler();
}

- (void)webView:(WKWebView *)webView
    runJavaScriptConfirmPanelWithMessage:(NSString *)message
                        initiatedByFrame:(WKFrameInfo *)frame
                       completionHandler:(void (^)(BOOL result))completionHandler {
    NSAlert *alert = [[NSAlert alloc] init];
    alert.alertStyle = NSAlertStyleWarning;
    alert.messageText = @"请确认操作";
    alert.informativeText = message ?: @"";
    [alert addButtonWithTitle:@"确定"];
    [alert addButtonWithTitle:@"取消"];
    NSModalResponse resp = [alert runModal];
    completionHandler(resp == NSAlertFirstButtonReturn);
}

- (void)webView:(WKWebView *)webView
    runOpenPanelWithParameters:(WKOpenPanelParameters *)parameters
              initiatedByFrame:(WKFrameInfo *)frame
             completionHandler:(void (^)(NSArray<NSURL *> *URLs))completionHandler {
    NSOpenPanel *panel = [NSOpenPanel openPanel];
    panel.canChooseFiles = YES;
    panel.canChooseDirectories = parameters.allowsDirectories;
    panel.allowsMultipleSelection = parameters.allowsMultipleSelection;
    [panel beginSheetModalForWindow:self.window completionHandler:^(NSModalResponse result) {
        completionHandler(result == NSModalResponseOK ? panel.URLs : nil);
    }];
}

- (BOOL)isLocalAstroLabURL:(NSURL *)url {
    if (!url) return NO;
    NSString *host = url.host.lowercaseString;
    if (!([host isEqualToString:@"127.0.0.1"] || [host isEqualToString:@"localhost"])) {
        return NO;
    }
    if (self.serverPort > 0 && url.port && url.port.intValue != self.serverPort) {
        return NO;
    }
    return YES;
}

- (WKWebView *)webView:(WKWebView *)webView
    createWebViewWithConfiguration:(WKWebViewConfiguration *)configuration
               forNavigationAction:(WKNavigationAction *)navigationAction
                    windowFeatures:(WKWindowFeatures *)windowFeatures {
    NSURL *url = navigationAction.request.URL;
    if (!url) return nil;
    if (![self isLocalAstroLabURL:url]) {
        // External links (e.g. target="_blank" credits/docs) open in the default browser, never replacing the workspace
        [[NSWorkspace sharedWorkspace] openURL:url];
        return nil;
    }
    if (navigationAction.shouldPerformDownload || [url.path containsString:@"/download"]) {
        [webView loadRequest:navigationAction.request];
    } else {
        [[NSWorkspace sharedWorkspace] openURL:url];
    }
    return nil;
}

- (void)webView:(WKWebView *)webView
    decidePolicyForNavigationAction:(WKNavigationAction *)navigationAction
                    decisionHandler:(void (^)(WKNavigationActionPolicy))decisionHandler {
    NSURL *url = navigationAction.request.URL;
    if (navigationAction.shouldPerformDownload) {
        decisionHandler(WKNavigationActionPolicyDownload);
        return;
    }
    if (navigationAction.targetFrame.isMainFrame && url &&
        ([url.scheme.lowercaseString isEqualToString:@"http"] || [url.scheme.lowercaseString isEqualToString:@"https"]) &&
        ![self isLocalAstroLabURL:url]) {
        [[NSWorkspace sharedWorkspace] openURL:url];
        decisionHandler(WKNavigationActionPolicyCancel);
        return;
    }
    decisionHandler(WKNavigationActionPolicyAllow);
}

- (void)webView:(WKWebView *)webView
    decidePolicyForNavigationResponse:(WKNavigationResponse *)navigationResponse
                      decisionHandler:(void (^)(WKNavigationResponsePolicy))decisionHandler {
    if (!navigationResponse.canShowMIMEType) {
        decisionHandler(WKNavigationResponsePolicyDownload);
        return;
    }
    if ([navigationResponse.response isKindOfClass:[NSHTTPURLResponse class]]) {
        NSHTTPURLResponse *httpResp = (NSHTTPURLResponse *)navigationResponse.response;
        NSString *disp = [httpResp.allHeaderFields[@"Content-Disposition"] lowercaseString];
        if (disp && [disp containsString:@"attachment"]) {
            decisionHandler(WKNavigationResponsePolicyDownload);
            return;
        }
    }
    decisionHandler(WKNavigationResponsePolicyAllow);
}

- (void)webView:(WKWebView *)webView
    navigationAction:(WKNavigationAction *)navigationAction
     didBecomeDownload:(WKDownload *)download {
    download.delegate = self;
}

- (void)webView:(WKWebView *)webView
    navigationResponse:(WKNavigationResponse *)navigationResponse
     didBecomeDownload:(WKDownload *)download {
    download.delegate = self;
}

- (void)download:(WKDownload *)download
    decideDestinationUsingResponse:(NSURLResponse *)response
                 suggestedFilename:(NSString *)suggestedFilename
                 completionHandler:(void (^)(NSURL * _Nullable destination))completionHandler {
    NSString *safeName = (suggestedFilename && suggestedFilename.length > 0) ? suggestedFilename.lastPathComponent : @"astrolab_export.zip";
    NSSavePanel *panel = [NSSavePanel savePanel];
    panel.nameFieldStringValue = safeName;
    [panel beginSheetModalForWindow:self.window completionHandler:^(NSModalResponse result) {
        if (result != NSModalResponseOK || !panel.URL) {
            completionHandler(nil);
            return;
        }
        // Snapshot destination existence & file identity IMMEDIATELY upon panel acceptance, BEFORE creating stagingDir (R7-P1-12, R8-P1-07).
        NSFileManager *fm = [NSFileManager defaultManager];
        [panel.URL removeAllCachedResourceValues];
        BOOL existedAtSelection = [fm fileExistsAtPath:panel.URL.path];
        id origFileId = nil;
        if (existedAtSelection) {
            BOOL gotOrigId = [panel.URL getResourceValue:&origFileId forKey:NSURLFileResourceIdentifierKey error:nil];
            if (!gotOrigId) origFileId = nil;
        }
        // Allocate temporary directory on the SAME volume as panel.URL via NSItemReplacementDirectory,
        // falling back ONLY to a hidden sibling directory on the destination volume (never cross-volume NSTemporaryDirectory).
        NSError *dirErr = nil;
        NSURL *stagingDir = [fm URLForDirectory:NSItemReplacementDirectory
                                       inDomain:NSUserDomainMask
                              appropriateForURL:panel.URL
                                         create:YES
                                          error:&dirErr];
        if (!stagingDir) {
            NSURL *parentDir = [panel.URL URLByDeletingLastPathComponent];
            NSString *siblingName = [NSString stringWithFormat:@".astrolab_dl_%@", [[NSUUID UUID] UUIDString]];
            NSURL *siblingDir = [parentDir URLByAppendingPathComponent:siblingName isDirectory:YES];
            NSError *sibErr = nil;
            if ([fm createDirectoryAtURL:siblingDir withIntermediateDirectories:NO attributes:nil error:&sibErr]) {
                stagingDir = siblingDir;
            } else {
                NSAlert *alert = [[NSAlert alloc] init];
                alert.alertStyle = NSAlertStyleWarning;
                alert.messageText = @"无法在目标磁盘创建临时导出目录";
                alert.informativeText = sibErr.localizedDescription ?: (dirErr.localizedDescription ?: @"目标目录不可写");
                [alert beginSheetModalForWindow:self.window completionHandler:nil];
                completionHandler(nil);
                return;
            }
        }
        NSURL *tempURL = [stagingDir URLByAppendingPathComponent:safeName];
        NSValue *key = [NSValue valueWithNonretainedObject:download];
        NSMutableDictionary<NSString *, id> *meta = [@{
            @"target": panel.URL,
            @"temp": tempURL,
            @"dir": stagingDir,
            @"existed": @(existedAtSelection)
        } mutableCopy];
        if (origFileId) meta[@"origFileId"] = origFileId;
        self.pendingDownloads[key] = meta;
        completionHandler(tempURL);
    }];
}

- (void)downloadDidFinish:(WKDownload *)download {
    NSValue *key = [NSValue valueWithNonretainedObject:download];
    NSDictionary<NSString *, id> *info = self.pendingDownloads[key];
    [self.pendingDownloads removeObjectForKey:key];
    if (!info) return;
    NSURL *targetURL = info[@"target"];
    NSURL *tempURL = info[@"temp"];
    NSURL *stagingDir = info[@"dir"];
    BOOL existedAtSelection = [info[@"existed"] boolValue];
    id origFileId = info[@"origFileId"];
    NSFileManager *fm = [NSFileManager defaultManager];

    void (^cleanupStaging)(void) = ^{
        [fm removeItemAtURL:tempURL error:nil];
        if (stagingDir) {
            [fm removeItemAtURL:stagingDir error:nil];
        }
    };
    void (^showSaveError)(NSError *) = ^(NSError *saveErr) {
        NSAlert *alert = [[NSAlert alloc] init];
        alert.alertStyle = NSAlertStyleWarning;
        alert.messageText = @"保存导出文件失败";
        alert.informativeText = saveErr.localizedDescription ?: @"无法写入目标路径";
        [alert beginSheetModalForWindow:self.window completionHandler:nil];
    };
    NSDictionary<NSString *, id> * (^snapshotTargetIdentity)(void) = ^NSDictionary<NSString *, id> *{
        [targetURL removeAllCachedResourceValues];
        BOOL exists = [fm fileExistsAtPath:targetURL.path];
        if (!exists) return @{@"exists": @NO};
        id fid = nil;
        BOOL gotFid = [targetURL getResourceValue:&fid forKey:NSURLFileResourceIdentifierKey error:nil];
        id mdate = nil;
        BOOL gotDate = [targetURL getResourceValue:&mdate forKey:NSURLContentModificationDateKey error:nil];
        id fsize = nil;
        BOOL gotSize = [targetURL getResourceValue:&fsize forKey:NSURLFileSizeKey error:nil];
        NSMutableDictionary<NSString *, id> *snap = [@{@"exists": @YES} mutableCopy];
        if (gotFid && fid) snap[@"fileId"] = fid;
        if (gotDate && mdate) snap[@"modDate"] = mdate;
        if (gotSize && fsize) snap[@"fileSize"] = fsize;
        return snap;
    };
    BOOL (^sameTargetSnapshot)(NSDictionary<NSString *, id> *, NSDictionary<NSString *, id> *) = ^BOOL(NSDictionary<NSString *, id> *a, NSDictionary<NSString *, id> *b) {
        if (![a[@"exists"] boolValue] || ![b[@"exists"] boolValue]) return NO;
        id fidA = a[@"fileId"];
        id fidB = b[@"fileId"];
        if (fidA || fidB) {
            return (fidA != nil && fidB != nil && [fidA isEqual:fidB]);
        }
        id dA = a[@"modDate"], dB = b[@"modDate"];
        id sA = a[@"fileSize"], sB = b[@"fileSize"];
        return (dA != nil && dB != nil && [dA isEqual:dB] && sA != nil && sB != nil && [sA isEqual:sB]);
    };
    __block void (^promptAndReplace)(NSString *);
    __weak typeof(self) weakSelf = self;
    promptAndReplace = ^(NSString *detailText) {
        NSDictionary<NSString *, id> *prePromptSnap = snapshotTargetIdentity();
        NSAlert *confirm = [[NSAlert alloc] init];
        confirm.alertStyle = NSAlertStyleWarning;
        confirm.messageText = @"目标路径已存在或发生变更";
        confirm.informativeText = detailText ?: [NSString stringWithFormat:@"下载期间“%@”处的文件已变化或无法校验同一性，是否覆盖？", targetURL.lastPathComponent];
        [confirm addButtonWithTitle:@"覆盖"];
        [confirm addButtonWithTitle:@"取消"];
        NSWindow *win = weakSelf.window;
        [confirm beginSheetModalForWindow:win completionHandler:^(NSModalResponse resp) {
            if (resp == NSAlertFirstButtonReturn) {
                NSDictionary<NSString *, id> *postPromptSnap = snapshotTargetIdentity();
                if (![postPromptSnap[@"exists"] boolValue]) {
                    NSError *mvErr = nil;
                    if ([fm moveItemAtURL:tempURL toURL:targetURL error:&mvErr]) {
                        if (stagingDir) [fm removeItemAtURL:stagingDir error:nil];
                        promptAndReplace = nil;
                        return;
                    }
                    if ([fm fileExistsAtPath:targetURL.path]) {
                        promptAndReplace([NSString stringWithFormat:@"确认覆盖瞬间“%@”处出现了新文件，是否覆盖？", targetURL.lastPathComponent]);
                        return;
                    }
                    cleanupStaging();
                    showSaveError(mvErr);
                    promptAndReplace = nil;
                    return;
                }
                if (!sameTargetSnapshot(prePromptSnap, postPromptSnap)) {
                    promptAndReplace([NSString stringWithFormat:@"确认覆盖期间“%@”再次被其他文件替换，是否仍要覆盖？", targetURL.lastPathComponent]);
                    return;
                }
                NSError *repErr = nil;
                BOOL ok = [fm replaceItemAtURL:targetURL
                                 withItemAtURL:tempURL
                                backupItemName:nil
                                       options:0
                              resultingItemURL:nil
                                         error:&repErr];
                cleanupStaging();
                if (!ok) showSaveError(repErr);
                promptAndReplace = nil;
            } else {
                cleanupStaging();
                promptAndReplace = nil;
            }
        }];
    };

    NSError *err = nil;
    if (existedAtSelection && [fm fileExistsAtPath:targetURL.path]) {
        [targetURL removeAllCachedResourceValues];
        id curFileId = nil;
        BOOL gotCurId = [targetURL getResourceValue:&curFileId forKey:NSURLFileResourceIdentifierKey error:nil];
        // Fail CLOSED: only replace silently when BOTH resource identifiers succeeded and match exactly (R8-P1-07).
        if (!(origFileId != nil && gotCurId && curFileId != nil && [origFileId isEqual:curFileId])) {
            promptAndReplace(nil);
            return;
        }
        BOOL ok = [fm replaceItemAtURL:targetURL
                         withItemAtURL:tempURL
                        backupItemName:nil
                               options:0
                      resultingItemURL:nil
                                 error:&err];
        cleanupStaging();
        if (!ok) showSaveError(err);
        promptAndReplace = nil;
        return;
    }

    // Destination did not exist when chosen (or was removed): attempt atomic non-overwriting move first.
    if ([fm moveItemAtURL:tempURL toURL:targetURL error:&err]) {
        if (stagingDir) [fm removeItemAtURL:stagingDir error:nil];
        promptAndReplace = nil;
        return;
    }

    // If another file appeared at targetURL in the meantime, ask for explicit overwrite confirmation (R6-P1-10, R7-P1-12, R8-P1-07).
    if ([fm fileExistsAtPath:targetURL.path]) {
        promptAndReplace(nil);
        return;
    }

    cleanupStaging();
    showSaveError(err);
    promptAndReplace = nil;
}

- (void)download:(WKDownload *)download
    didFailWithError:(NSError *)error
          resumeData:(NSData *)resumeData {
    NSValue *key = [NSValue valueWithNonretainedObject:download];
    NSDictionary<NSString *, id> *info = self.pendingDownloads[key];
    [self.pendingDownloads removeObjectForKey:key];
    NSFileManager *fm = [NSFileManager defaultManager];
    if (info[@"temp"]) {
        [fm removeItemAtURL:info[@"temp"] error:nil];
    }
    if (info[@"dir"]) {
        [fm removeItemAtURL:info[@"dir"] error:nil];
    }
    NSAlert *alert = [[NSAlert alloc] init];
    alert.alertStyle = NSAlertStyleWarning;
    alert.messageText = @"导出下载失败";
    alert.informativeText = error.localizedDescription ?: @"下载被中断";
    [alert beginSheetModalForWindow:self.window completionHandler:nil];
}

- (BOOL)applicationShouldTerminateAfterLastWindowClosed:(NSApplication *)sender {
    return YES;
}

- (void)applicationWillTerminate:(NSNotification *)notification {
    if (self.serverTask && self.serverTask.isRunning) {
        [self.serverTask terminate];
    }
}

@end

int main(int argc, const char *argv[]) {
    @autoreleasepool {
        // Support direct CLI smoke test (`AstroLab --clean-smoke-test`)
        for (int i = 1; i < argc; i++) {
            if (strcmp(argv[i], "--clean-smoke-test") == 0 || strcmp(argv[i], "--help") == 0) {
                NSString *exePath = [[NSString stringWithUTF8String:argv[0]] stringByResolvingSymlinksInPath];
                NSString *contentsDir = [[exePath stringByDeletingLastPathComponent] stringByDeletingLastPathComponent];
                NSString *resDir = [contentsDir stringByAppendingPathComponent:@"Resources"];
                NSString *entryPy = [resDir stringByAppendingPathComponent:@"app/macos_app/astro_app_entry.py"];

                NSMutableDictionary<NSString *, NSString *> *env =
                    [NSMutableDictionary dictionaryWithDictionary:[[NSProcessInfo processInfo] environment]];
                NSString *pyExec = resolvePythonExecutable(resDir, env);
                for (NSString *k in env) {
                    setenv(k.UTF8String, env[k].UTF8String, 1);
                }

                char **newArgv = calloc((size_t)(argc + 2), sizeof(char *));
                newArgv[0] = strdup(pyExec.UTF8String);
                newArgv[1] = strdup(entryPy.UTF8String);
                for (int j = 1; j < argc; j++) {
                    newArgv[j + 1] = (char *)argv[j];
                }
                newArgv[argc + 1] = NULL;
                execv(pyExec.UTF8String, newArgv);
                perror("execv python3 failed");
                return 1;
            }
        }

        NSApplication *app = [NSApplication sharedApplication];
        [app setActivationPolicy:NSApplicationActivationPolicyRegular];
        AstroLabAppDelegate *delegate = [[AstroLabAppDelegate alloc] init];
        app.delegate = delegate;
        [app run];
        return 0;
    }
}

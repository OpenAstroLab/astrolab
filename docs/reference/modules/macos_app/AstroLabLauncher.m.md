# AstroLab reference for `macos_app/AstroLabLauncher.m`

[Function index](../../README.md) · [Source file](../../../../macos_app/AstroLabLauncher.m)

## `findFreeLocalPort`

```objectivec
static int findFreeLocalPort(void)
```

[Source](../../../../macos_app/AstroLabLauncher.m#L12-L41)

## `resolvePythonExecutable`

```objectivec
static NSString *resolvePythonExecutable(NSString *resDir, NSMutableDictionary<NSString *, NSString *> *envOut)
```

[Source](../../../../macos_app/AstroLabLauncher.m#L43-L94)

## `AstroLabAppDelegate.init`

```objectivec
- (instancetype)init
```

[Source](../../../../macos_app/AstroLabLauncher.m#L108-L113)

## `AstroLabAppDelegate.appShortVersion`

```objectivec
- (NSString *)appShortVersion
```

[Source](../../../../macos_app/AstroLabLauncher.m#L115-L118)

## `AstroLabAppDelegate.dispatchFrontendCommand:`

```objectivec
- (void)dispatchFrontendCommand:(NSString *)cmd
```

[Source](../../../../macos_app/AstroLabLauncher.m#L120-L126)

## `AstroLabAppDelegate.menuDispatchCommand:`

```objectivec
- (void)menuDispatchCommand:(NSMenuItem *)sender
```

[Source](../../../../macos_app/AstroLabLauncher.m#L128-L132)

## `AstroLabAppDelegate.makeDispatchMenuItem:command:key:modifiers:`

```objectivec
- (NSMenuItem *)makeDispatchMenuItem:(NSString *)title command:(NSString *)cmd key:(NSString *)key modifiers:(NSEventModifierFlags)mods
```

[Source](../../../../macos_app/AstroLabLauncher.m#L134-L140)

## `AstroLabAppDelegate.setupMenus`

```objectivec
- (void)setupMenus
```

[Source](../../../../macos_app/AstroLabLauncher.m#L142-L189)

## `AstroLabAppDelegate.applicationDidFinishLaunching:`

```objectivec
- (void)applicationDidFinishLaunching:(NSNotification *)notification
```

[Source](../../../../macos_app/AstroLabLauncher.m#L191-L227)

## `AstroLabAppDelegate.startBackendServer`

```objectivec
- (void)startBackendServer
```

[Source](../../../../macos_app/AstroLabLauncher.m#L229-L270)

## `AstroLabAppDelegate.pollBackendHealthWithAttempt:logPath:`

```objectivec
- (void)pollBackendHealthWithAttempt:(int)attempt logPath:(NSString *)logPath
```

[Source](../../../../macos_app/AstroLabLauncher.m#L272-L304)

## `AstroLabAppDelegate.postOpenLocalFile:`

```objectivec
- (void)postOpenLocalFile:(NSString *)filePath
```

[Source](../../../../macos_app/AstroLabLauncher.m#L306-L344)

## `AstroLabAppDelegate.flushPendingOpenFiles`

```objectivec
- (void)flushPendingOpenFiles
```

[Source](../../../../macos_app/AstroLabLauncher.m#L346-L353)

## `AstroLabAppDelegate.application:openFiles:`

```objectivec
- (void)application:(NSApplication *)sender openFiles:(NSArray<NSString *> *)filenames
```

[Source](../../../../macos_app/AstroLabLauncher.m#L355-L359)

## `AstroLabAppDelegate.openDocumentDialog:`

```objectivec
- (void)openDocumentDialog:(id)sender
```

[Source](../../../../macos_app/AstroLabLauncher.m#L361-L371)

## `AstroLabAppDelegate.openInExternalBrowser:`

```objectivec
- (void)openInExternalBrowser:(id)sender
```

[Source](../../../../macos_app/AstroLabLauncher.m#L373-L378)

## `AstroLabAppDelegate.reloadWebView:`

```objectivec
- (void)reloadWebView:(id)sender
```

[Source](../../../../macos_app/AstroLabLauncher.m#L380-L382)

## `AstroLabAppDelegate.webView:runJavaScriptAlertPanelWithMessage:initiatedByFrame:completionHandler:`

```objectivec
- (void)webView:(WKWebView *)webView runJavaScriptAlertPanelWithMessage:(NSString *)message initiatedByFrame:(WKFrameInfo *)frame completionHandler:(void (^)(void))completionHandler
```

[Source](../../../../macos_app/AstroLabLauncher.m#L385-L396)

## `AstroLabAppDelegate.webView:runJavaScriptConfirmPanelWithMessage:initiatedByFrame:completionHandler:`

```objectivec
- (void)webView:(WKWebView *)webView runJavaScriptConfirmPanelWithMessage:(NSString *)message initiatedByFrame:(WKFrameInfo *)frame completionHandler:(void (^)(BOOL result))completionHandler
```

[Source](../../../../macos_app/AstroLabLauncher.m#L398-L410)

## `AstroLabAppDelegate.webView:runOpenPanelWithParameters:initiatedByFrame:completionHandler:`

```objectivec
- (void)webView:(WKWebView *)webView runOpenPanelWithParameters:(WKOpenPanelParameters *)parameters initiatedByFrame:(WKFrameInfo *)frame completionHandler:(void (^)(NSArray<NSURL *> *URLs))completionHandler
```

[Source](../../../../macos_app/AstroLabLauncher.m#L412-L423)

## `AstroLabAppDelegate.applicationShouldTerminateAfterLastWindowClosed:`

```objectivec
- (BOOL)applicationShouldTerminateAfterLastWindowClosed:(NSApplication *)sender
```

[Source](../../../../macos_app/AstroLabLauncher.m#L425-L427)

## `AstroLabAppDelegate.applicationWillTerminate:`

```objectivec
- (void)applicationWillTerminate:(NSNotification *)notification
```

[Source](../../../../macos_app/AstroLabLauncher.m#L429-L433)

## `main`

```objectivec
int main(int argc, const char *argv[])
```

[Source](../../../../macos_app/AstroLabLauncher.m#L437-L474) · [Call site in process_registry_demo.py](../../../../examples/process_registry_demo.py#L69)

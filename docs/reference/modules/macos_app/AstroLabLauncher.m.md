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

[Source](../../../../macos_app/AstroLabLauncher.m#L109-L115)

## `AstroLabAppDelegate.appShortVersion`

```objectivec
- (NSString *)appShortVersion
```

[Source](../../../../macos_app/AstroLabLauncher.m#L117-L120)

## `AstroLabAppDelegate.dispatchFrontendCommand:`

```objectivec
- (void)dispatchFrontendCommand:(NSString *)cmd
```

[Source](../../../../macos_app/AstroLabLauncher.m#L122-L128)

## `AstroLabAppDelegate.menuDispatchCommand:`

```objectivec
- (void)menuDispatchCommand:(NSMenuItem *)sender
```

[Source](../../../../macos_app/AstroLabLauncher.m#L130-L134)

## `AstroLabAppDelegate.makeDispatchMenuItem:command:key:modifiers:`

```objectivec
- (NSMenuItem *)makeDispatchMenuItem:(NSString *)title command:(NSString *)cmd key:(NSString *)key modifiers:(NSEventModifierFlags)mods
```

[Source](../../../../macos_app/AstroLabLauncher.m#L136-L142)

## `AstroLabAppDelegate.setupMenus`

```objectivec
- (void)setupMenus
```

[Source](../../../../macos_app/AstroLabLauncher.m#L144-L191)

## `AstroLabAppDelegate.applicationDidFinishLaunching:`

```objectivec
- (void)applicationDidFinishLaunching:(NSNotification *)notification
```

[Source](../../../../macos_app/AstroLabLauncher.m#L193-L229)

## `AstroLabAppDelegate.startBackendServer`

```objectivec
- (void)startBackendServer
```

[Source](../../../../macos_app/AstroLabLauncher.m#L231-L272)

## `AstroLabAppDelegate.pollBackendHealthWithAttempt:logPath:`

```objectivec
- (void)pollBackendHealthWithAttempt:(int)attempt logPath:(NSString *)logPath
```

[Source](../../../../macos_app/AstroLabLauncher.m#L274-L306)

## `AstroLabAppDelegate.postOpenLocalFile:`

```objectivec
- (void)postOpenLocalFile:(NSString *)filePath
```

[Source](../../../../macos_app/AstroLabLauncher.m#L308-L346)

## `AstroLabAppDelegate.flushPendingOpenFiles`

```objectivec
- (void)flushPendingOpenFiles
```

[Source](../../../../macos_app/AstroLabLauncher.m#L348-L355)

## `AstroLabAppDelegate.application:openFiles:`

```objectivec
- (void)application:(NSApplication *)sender openFiles:(NSArray<NSString *> *)filenames
```

[Source](../../../../macos_app/AstroLabLauncher.m#L357-L361)

## `AstroLabAppDelegate.openDocumentDialog:`

```objectivec
- (void)openDocumentDialog:(id)sender
```

[Source](../../../../macos_app/AstroLabLauncher.m#L363-L373)

## `AstroLabAppDelegate.openInExternalBrowser:`

```objectivec
- (void)openInExternalBrowser:(id)sender
```

[Source](../../../../macos_app/AstroLabLauncher.m#L375-L380)

## `AstroLabAppDelegate.reloadWebView:`

```objectivec
- (void)reloadWebView:(id)sender
```

[Source](../../../../macos_app/AstroLabLauncher.m#L382-L384)

## `AstroLabAppDelegate.webView:runJavaScriptAlertPanelWithMessage:initiatedByFrame:completionHandler:`

```objectivec
- (void)webView:(WKWebView *)webView runJavaScriptAlertPanelWithMessage:(NSString *)message initiatedByFrame:(WKFrameInfo *)frame completionHandler:(void (^)(void))completionHandler
```

[Source](../../../../macos_app/AstroLabLauncher.m#L387-L398)

## `AstroLabAppDelegate.webView:runJavaScriptConfirmPanelWithMessage:initiatedByFrame:completionHandler:`

```objectivec
- (void)webView:(WKWebView *)webView runJavaScriptConfirmPanelWithMessage:(NSString *)message initiatedByFrame:(WKFrameInfo *)frame completionHandler:(void (^)(BOOL result))completionHandler
```

[Source](../../../../macos_app/AstroLabLauncher.m#L400-L412)

## `AstroLabAppDelegate.webView:runOpenPanelWithParameters:initiatedByFrame:completionHandler:`

```objectivec
- (void)webView:(WKWebView *)webView runOpenPanelWithParameters:(WKOpenPanelParameters *)parameters initiatedByFrame:(WKFrameInfo *)frame completionHandler:(void (^)(NSArray<NSURL *> *URLs))completionHandler
```

[Source](../../../../macos_app/AstroLabLauncher.m#L414-L425)

## `AstroLabAppDelegate.isLocalAstroLabURL:`

```objectivec
- (BOOL)isLocalAstroLabURL:(NSURL *)url
```

[Source](../../../../macos_app/AstroLabLauncher.m#L427-L437)

## `AstroLabAppDelegate.webView:createWebViewWithConfiguration:forNavigationAction:windowFeatures:`

```objectivec
- (WKWebView *)webView:(WKWebView *)webView createWebViewWithConfiguration:(WKWebViewConfiguration *)configuration forNavigationAction:(WKNavigationAction *)navigationAction windowFeatures:(WKWindowFeatures *)windowFeatures
```

[Source](../../../../macos_app/AstroLabLauncher.m#L439-L456)

## `AstroLabAppDelegate.webView:decidePolicyForNavigationAction:decisionHandler:`

```objectivec
- (void)webView:(WKWebView *)webView decidePolicyForNavigationAction:(WKNavigationAction *)navigationAction decisionHandler:(void (^)(WKNavigationActionPolicy))decisionHandler
```

[Source](../../../../macos_app/AstroLabLauncher.m#L458-L474)

## `AstroLabAppDelegate.webView:decidePolicyForNavigationResponse:decisionHandler:`

```objectivec
- (void)webView:(WKWebView *)webView decidePolicyForNavigationResponse:(WKNavigationResponse *)navigationResponse decisionHandler:(void (^)(WKNavigationResponsePolicy))decisionHandler
```

[Source](../../../../macos_app/AstroLabLauncher.m#L476-L492)

## `AstroLabAppDelegate.webView:navigationAction:didBecomeDownload:`

```objectivec
- (void)webView:(WKWebView *)webView navigationAction:(WKNavigationAction *)navigationAction didBecomeDownload:(WKDownload *)download
```

[Source](../../../../macos_app/AstroLabLauncher.m#L494-L498)

## `AstroLabAppDelegate.webView:navigationResponse:didBecomeDownload:`

```objectivec
- (void)webView:(WKWebView *)webView navigationResponse:(WKNavigationResponse *)navigationResponse didBecomeDownload:(WKDownload *)download
```

[Source](../../../../macos_app/AstroLabLauncher.m#L500-L504)

## `AstroLabAppDelegate.download:decideDestinationUsingResponse:suggestedFilename:completionHandler:`

```objectivec
- (void)download:(WKDownload *)download decideDestinationUsingResponse:(NSURLResponse *)response suggestedFilename:(NSString *)suggestedFilename completionHandler:(void (^)(NSURL * _Nullable destination))completionHandler
```

[Source](../../../../macos_app/AstroLabLauncher.m#L506-L564)

## `AstroLabAppDelegate.downloadDidFinish:`

```objectivec
- (void)downloadDidFinish:(WKDownload *)download
```

[Source](../../../../macos_app/AstroLabLauncher.m#L566-L707)

## `AstroLabAppDelegate.download:didFailWithError:resumeData:`

```objectivec
- (void)download:(WKDownload *)download didFailWithError:(NSError *)error resumeData:(NSData *)resumeData
```

[Source](../../../../macos_app/AstroLabLauncher.m#L709-L727)

## `AstroLabAppDelegate.applicationShouldTerminateAfterLastWindowClosed:`

```objectivec
- (BOOL)applicationShouldTerminateAfterLastWindowClosed:(NSApplication *)sender
```

[Source](../../../../macos_app/AstroLabLauncher.m#L729-L731)

## `AstroLabAppDelegate.applicationWillTerminate:`

```objectivec
- (void)applicationWillTerminate:(NSNotification *)notification
```

[Source](../../../../macos_app/AstroLabLauncher.m#L733-L737)

## `main`

```objectivec
int main(int argc, const char *argv[])
```

[Source](../../../../macos_app/AstroLabLauncher.m#L741-L778) · [Call site in process_registry_demo.py](../../../../examples/process_registry_demo.py#L69)

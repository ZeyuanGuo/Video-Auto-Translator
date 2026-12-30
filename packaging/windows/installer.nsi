; Windows 安装程序，由 build.py 调用。不需要管理员密码，不联网，也不需要使用者做选择。
; 再次运行就是修复或升级：只替换程序，视频、模型、设置和密钥都在另外的文件夹里，不会动。

Target amd64-unicode
ManifestDPIAware true
SetCompressor ${COMPRESSOR} ; 不用 /SOLID：它要先把全部内容解到系统盘的临时目录，系统盘满时换盘也装不了
!include MUI2.nsh
!include LogicLib.nsh
!include FileFunc.nsh
!include WinVer.nsh
!include x64.nsh
!include StrFunc.nsh
${StrLoc}

!define NAME "视频翻译"
!define UNINSTALL_KEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\VAT"

Name "${NAME}"
OutFile "${OUTPUT}"
RequestExecutionLevel user
ShowInstDetails nevershow
ShowUninstDetails nevershow
BrandingText "视频翻译 ${VERSION}"
VIProductVersion "${VERSION}.0"
VIAddVersionKey /LANG=2052 "ProductName" "${NAME}"
VIAddVersionKey /LANG=2052 "FileDescription" "视频翻译安装程序"
VIAddVersionKey /LANG=2052 "FileVersion" "${VERSION}"
VIAddVersionKey /LANG=2052 "LegalCopyright" "GPL-3.0"

!define MUI_ICON "${STAGE}\..\setup.ico" ; 与程序的图标不同，桌面上不会点错
!define MUI_UNICON "${STAGE}\app.ico"
!define MUI_WELCOMEFINISHPAGE_BITMAP "${STAGE}\..\side.bmp"
!define MUI_WELCOMEFINISHPAGE_BITMAP_STRETCH FitControl ; 按高度缩放时，图片在有的字体下会盖住文字
!define MUI_WELCOMEPAGE_TITLE "安装“视频翻译”"
!define MUI_WELCOMEPAGE_TEXT "给外语视频自动加上中文字幕。$\r$\n$\r$\n点“安装”，等几分钟就好，中途不需要做任何选择。$\r$\n$\r$\n以前装过也没关系：重新安装会修复或更新程序，已有的视频和设置都会保留。"
!define MUI_FINISHPAGE_TITLE "安装好了"
!define MUI_FINISHPAGE_TEXT "以后双击桌面上的“视频翻译”图标就能打开。$\r$\n$\r$\n第一次打开会自动下载需要的文件，请保持电脑联网。$\r$\n$\r$\n如果先看到浏览器的欢迎页，按提示点完就行。"
!define MUI_FINISHPAGE_TEXT_LARGE ; 默认的高度放不下三段话
!define MUI_FINISHPAGE_RUN
!define MUI_FINISHPAGE_RUN_TEXT "现在打开"
!define MUI_FINISHPAGE_RUN_FUNCTION OpenProgram
!define MUI_ABORTWARNING
!define MUI_ABORTWARNING_TEXT "还没有安装完，确定要退出吗？"

!define MUI_PAGE_CUSTOMFUNCTION_SHOW RenameNextButton
!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH
!define MUI_UNCONFIRMPAGE_TEXT_TOP "将删除程序。您的视频和设置会保留。$\r$\n下载好的识别模型要不要一起删，稍后会问您。"
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "SimpChinese"
SetFont /LANG=${LANG_SIMPCHINESE} "Microsoft YaHei UI" 9 ; 默认的宋体字小、行距挤

Var Roomiest
Var RoomiestFree
Var OldProgram ; 换位置安装时，原来那一份所在的文件夹

Function RenameNextButton
  GetDlgItem $0 $HWNDPARENT 1
  SendMessage $0 ${WM_SETTEXT} 0 "STR:安装"
FunctionEnd

Function OpenProgram
  SetOutPath "$INSTDIR\app"
  Exec '"$INSTDIR\python\pythonw.exe" -m vat_start'
FunctionEnd

; ---- 装在哪里：优先原来的位置，其次个人目录；空间不够或写不进去时换剩余空间最大的磁盘 ----

Var Tried ; 已经试过、写不进去的盘符

Function FindRoomiestDrive ; FileFunc 的 GetDrives 在 64 位安装程序里会崩溃，所以逐个盘符检查
  StrCpy $RoomiestFree 0
  ${For} $3 67 90 ; C 到 Z
    IntFmt $4 "%c" $3
    ${StrLoc} $6 $Tried $4 ">"
    System::Call 'kernel32::GetDriveType(t "$4:\")i.r5'
    ${If} $5 = 3 ; 固定磁盘
    ${AndIf} $6 == ""
      ${DriveSpace} "$4:\" "/D=F /S=M" $0
      ${If} $0 > $RoomiestFree
        StrCpy $RoomiestFree $0
        StrCpy $Roomiest $4
      ${EndIf}
    ${EndIf}
  ${Next}
FunctionEnd

Function CanInstall ; $INSTDIR 所在的磁盘空间够、也写得进去时 $0 为 yes。$1 是需要的 MB 数
  StrCpy $2 $INSTDIR 3
  ${DriveSpace} "$2" "/D=F /S=M" $0
  ${If} $0 < $1
    StrCpy $0 "no"
    Return
  ${EndIf}
  StrCpy $6 "new"
  ${If} ${FileExists} "$INSTDIR\*.*"
    StrCpy $6 "existing"
  ${EndIf}
  ClearErrors
  CreateDirectory $INSTDIR
  FileOpen $2 "$INSTDIR\write-test" w
  FileWrite $2 "1"
  FileClose $2
  ${If} ${Errors}
    StrCpy $0 "no"
  ${Else}
    StrCpy $0 "yes"
  ${EndIf}
  Delete "$INSTDIR\write-test"
  ${If} $6 == "new"
    RMDir $INSTDIR
  ${EndIf}
FunctionEnd

Function .onInit
  ${IfNot} ${RunningX64}
    MessageBox MB_ICONSTOP "这台电脑的系统是 32 位的，不能使用这个程序。" /SD IDOK
    Abort
  ${EndIf}
  ${IfNot} ${AtLeastWin10}
    MessageBox MB_ICONSTOP "需要 Windows 10 或更新的系统。" /SD IDOK
    Abort
  ${EndIf}
  IntOp $1 ${SIZE_KB} / 1024
  IntOp $1 $1 + 500
  ReadRegStr $0 HKCU "${UNINSTALL_KEY}" "InstallLocation"
  ${If} $0 != ""
  ${AndIf} ${FileExists} "$0\*.*"
    StrCpy $INSTDIR $0
    Call CanInstall
    ${If} $0 == "yes"
      Return
    ${EndIf}
    StrCpy $OldProgram $INSTDIR ; 原来的位置装不下了，换个地方，装好后再删掉它
  ${EndIf}
  StrCpy $INSTDIR "$LOCALAPPDATA\Programs\VAT"
  Call CanInstall
  ${DoWhile} $0 != "yes"
    Call FindRoomiestDrive
    ${If} $RoomiestFree < $1
      MessageBox MB_ICONSTOP "没有可以安装的位置。安装需要 $1 MB，请删掉一些不用的文件后，再运行一次安装程序。" /SD IDOK
      Abort
    ${EndIf}
    StrCpy $INSTDIR "$Roomiest:\VAT-Program"
    StrCpy $Tried "$Tried$Roomiest"
    Call CanInstall
  ${Loop}
  ${If} $OldProgram == $INSTDIR ; 最后还是装在原来的位置，不能当成旧的删掉
    StrCpy $OldProgram ""
  ${EndIf}
FunctionEnd

; ---- 关闭正在运行的程序 ----

!macro StopProgram un
Function ${un}IsRunning ; 正在运行的程序文件不能写入。结果放在 $0
  StrCpy $0 ""
  ${If} ${FileExists} "$INSTDIR\python\python.exe"
    ClearErrors
    FileOpen $1 "$INSTDIR\python\python.exe" a
    ${If} ${Errors}
      StrCpy $0 "running"
    ${Else}
      FileClose $1
    ${EndIf}
    ClearErrors
    FileOpen $1 "$INSTDIR\python\pythonw.exe" a
    ${If} ${Errors}
      StrCpy $0 "running"
    ${Else}
      FileClose $1
    ${EndIf}
  ${EndIf}
FunctionEnd

Function ${un}StopProgram
  ${If} ${FileExists} "$INSTDIR\python\pythonw.exe"
    DetailPrint "正在关闭已经打开的程序"
    SetOutPath "$TEMP"
    ExecWait '"$INSTDIR\python\pythonw.exe" -m vat_start --stop'
  ${EndIf}
  Call ${un}IsRunning
  ${If} $0 == "running" ; 旧程序损坏，自己关不掉
    ; 位置经环境变量传过去：直接写进命令的话，用户名里有单引号时会出错
    System::Call 'kernel32::SetEnvironmentVariable(t "VAT_PROGRAM", t "$INSTDIR")'
    nsExec::Exec `powershell -NoProfile -ExecutionPolicy Bypass -Command "Get-Process | Where-Object { $$_.Path -and $$_.Path.StartsWith($$env:VAT_PROGRAM + '\') } | Stop-Process -Force"`
    Pop $0
    Sleep 1500
    Call ${un}IsRunning
  ${EndIf}
  ${If} $0 == "running"
    MessageBox MB_ICONEXCLAMATION "“视频翻译”还在运行，关不掉。$\r$\n$\r$\n请重启电脑，然后再运行一次。" /SD IDOK
    Quit
  ${EndIf}
FunctionEnd
!macroend
!insertmacro StopProgram ""
!insertmacro StopProgram "un."

; ---- 安装：旧程序先改名留着，新程序装好并检查过才删掉；中途失败就换回去 ----

!macro SetAside name
  ${If} ${FileExists} "$INSTDIR\${name}-旧\*.*"
    RMDir /r "$INSTDIR\${name}" ; 上次装到一半断电了，“旧”的那一份才是完整的
  ${ElseIf} ${FileExists} "$INSTDIR\${name}\*.*"
    ClearErrors
    Rename "$INSTDIR\${name}" "$INSTDIR\${name}-旧"
    ${If} ${Errors}
      Call PutBack
      MessageBox MB_ICONEXCLAMATION "旧程序的文件正在被别的程序使用，换不掉。$\r$\n$\r$\n请重启电脑，然后再运行一次。" /SD IDOK
      Quit
    ${EndIf}
  ${EndIf}
!macroend

!macro PutBackOne name
  ${If} ${FileExists} "$INSTDIR\${name}-旧\*.*"
    RMDir /r "$INSTDIR\${name}"
    Rename "$INSTDIR\${name}-旧" "$INSTDIR\${name}"
  ${EndIf}
!macroend

Function PutBack
  SetOutPath "$TEMP" ; 离开安装目录，否则改不了名
  !insertmacro PutBackOne python
  !insertmacro PutBackOne app
  !insertmacro PutBackOne ffmpeg
FunctionEnd

Function .onInstFailed
  Call PutBack
FunctionEnd

Function InstallFailed
  Call PutBack
  ${If} ${FileExists} "$INSTDIR\python\pythonw.exe"
    StrCpy $1 "$\r$\n$\r$\n原来的程序没有受影响，可以继续使用。"
  ${Else}
    StrCpy $1 ""
  ${EndIf}
  MessageBox MB_ICONSTOP "有文件没有装好，可能是磁盘满了，或者被杀毒软件拦住了。$\r$\n$\r$\n请清理磁盘，并在杀毒软件的“隔离区”或“拦截记录”里看看有没有这个程序的文件，然后再运行一次安装程序。$1" /SD IDOK
  SetErrorLevel 2
  Quit
FunctionEnd

Section
  ${If} $OldProgram != ""
    StrCpy $R9 $INSTDIR
    StrCpy $INSTDIR $OldProgram
    Call StopProgram
    StrCpy $INSTDIR $R9
  ${EndIf}
  Call StopProgram
  DetailPrint "正在安装，请不要关闭这个窗口"
  SetDetailsPrint none ; 不显示一个个文件名
  !insertmacro SetAside python
  !insertmacro SetAside app
  !insertmacro SetAside ffmpeg
  SetOutPath "$INSTDIR"
  ClearErrors
  File /r "${STAGE}\*.*"
  ${If} ${Errors}
    Call InstallFailed
  ${EndIf}
  SetDetailsPrint both
  DetailPrint "正在检查程序，可能要几分钟，请不要关闭这个窗口"
  SetDetailsPrint none
  SetOutPath "$INSTDIR\app"
  ClearErrors
  ExecWait '"$INSTDIR\python\pythonw.exe" -m vat_start --check' $0
  ${If} ${Errors}
  ${OrIf} $0 != 0
    Call InstallFailed
  ${EndIf}
  RMDir /r "$INSTDIR\python-旧"
  RMDir /r "$INSTDIR\app-旧"
  RMDir /r "$INSTDIR\ffmpeg-旧"
  ${If} $OldProgram != ""
    RMDir /r "$OldProgram\python"
    RMDir /r "$OldProgram\app"
    RMDir /r "$OldProgram\ffmpeg"
    Delete "$OldProgram\app.ico"
    Delete "$OldProgram\卸载.exe"
    RMDir "$OldProgram"
  ${EndIf}
  WriteUninstaller "$INSTDIR\卸载.exe"

  SetOutPath "$INSTDIR\app" ; 快捷方式的起始位置
  ClearErrors
  CreateShortcut "$DESKTOP\${NAME}.lnk" "$INSTDIR\python\pythonw.exe" "-m vat_start" "$INSTDIR\app.ico"
  ${If} ${Errors}
    MessageBox MB_ICONINFORMATION "桌面图标没有建成功。以后可以点“开始”菜单，找到“视频翻译”打开。" /SD IDOK
  ${EndIf}
  CreateShortcut "$SMPROGRAMS\${NAME}.lnk" "$INSTDIR\python\pythonw.exe" "-m vat_start" "$INSTDIR\app.ico"

  WriteRegStr HKCU "${UNINSTALL_KEY}" "DisplayName" "${NAME}"
  WriteRegStr HKCU "${UNINSTALL_KEY}" "DisplayVersion" "${VERSION}"
  WriteRegStr HKCU "${UNINSTALL_KEY}" "DisplayIcon" "$INSTDIR\app.ico"
  WriteRegStr HKCU "${UNINSTALL_KEY}" "Publisher" "VAT"
  WriteRegStr HKCU "${UNINSTALL_KEY}" "InstallLocation" "$INSTDIR"
  WriteRegStr HKCU "${UNINSTALL_KEY}" "UninstallString" '"$INSTDIR\卸载.exe"'
  WriteRegStr HKCU "${UNINSTALL_KEY}" "QuietUninstallString" '"$INSTDIR\卸载.exe" /S'
  WriteRegDWORD HKCU "${UNINSTALL_KEY}" "EstimatedSize" ${SIZE_KB}
  WriteRegDWORD HKCU "${UNINSTALL_KEY}" "NoModify" 1
  WriteRegDWORD HKCU "${UNINSTALL_KEY}" "NoRepair" 1
SectionEnd

; ---- 卸载：删掉程序，保留视频和设置；模型和显卡组件由使用者决定 ----

Section "Uninstall"
  Call un.StopProgram
  DetailPrint "正在卸载"
  SetDetailsPrint none
  SetOutPath "$TEMP" ; 离开安装目录，否则删不掉
  ${If} ${FileExists} "$INSTDIR\python\pythonw.exe"
    ${If} ${Silent}
      ExecWait '"$INSTDIR\python\pythonw.exe" -m vat_start --uninstall --quiet'
    ${Else}
      ExecWait '"$INSTDIR\python\pythonw.exe" -m vat_start --uninstall'
    ${EndIf}
  ${EndIf}
  RMDir /r "$INSTDIR\python"
  RMDir /r "$INSTDIR\app"
  RMDir /r "$INSTDIR\ffmpeg"
  RMDir /r "$INSTDIR\python-旧"
  RMDir /r "$INSTDIR\app-旧"
  RMDir /r "$INSTDIR\ffmpeg-旧"
  Delete "$INSTDIR\app.ico"
  Delete "$INSTDIR\卸载.exe"
  RMDir "$INSTDIR"
  Delete "$DESKTOP\${NAME}.lnk"
  Delete "$SMPROGRAMS\${NAME}.lnk"
  DeleteRegKey HKCU "${UNINSTALL_KEY}"
SectionEnd

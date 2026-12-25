!include "LogicLib.nsh"
!include "FileFunc.nsh"
!define APPKEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\SoulXSingerStudio"
!define APPDEFAULT "$LOCALAPPDATA\Programs\Loxi Singer Studio"
!define PROJECTID "LoxiSingerStudio.Project"
!define PROJECTKEY "Software\Classes\${PROJECTID}"
!define EXTKEY "Software\Classes\.sxstudio"
Unicode true
Target amd64-unicode
Icon "${PAYLOAD}\studio\assets\loxi.ico"
UninstallIcon "${PAYLOAD}\studio\assets\loxi.ico"
RequestExecutionLevel user
Name "Loxi Singer Studio"
OutFile "${OUTFILE}"
InstallDir "${APPDEFAULT}"
SetCompressor zlib
AllowSkipFiles off
Var stage
Page directory
Page instfiles
LoadLanguageFile "${NSISDIR}\Contrib\Language files\English.nlf"
LoadLanguageFile "${NSISDIR}\Contrib\Language files\SimpChinese.nlf"
LangString Busy ${LANG_ENGLISH} "Please save your work and exit Studio, including background installations. Close any program using the installation folder, then retry. Check write permissions if this continues."
LangString Busy ${LANG_SIMPCHINESE} "请保存工程，退出 Studio，等待后台安装结束。关闭占用安装目录的程序后重试。若仍失败，请检查目录写入权限。"
LangString Other ${LANG_ENGLISH} "This folder contains files from another application. Choose an empty folder or the previous Studio installation."
LangString Other ${LANG_SIMPCHINESE} "此目录包含同名文件，请选择空目录或原来的 Studio 安装目录。"
LangString Restore ${LANG_ENGLISH} "Some files could not be restored. The backup is in $stage\old."
LangString Restore ${LANG_SIMPCHINESE} "部分文件未能恢复，请保留备份目录 $stage\old。"

Function .onInit
  ; Preserve an explicit /D=... override. Older installers only wrote UninstallString.
  ${If} $INSTDIR != "${APPDEFAULT}"
    Return
  ${EndIf}
  ReadRegStr $0 HKCU "${APPKEY}" "InstallLocation"
  ${IfNot} ${FileExists} "$0\studio\__init__.py"
    ReadRegStr $0 HKCU "${APPKEY}" "UninstallString"
    ${If} $0 != ""
      StrCpy $1 $0 1
      ${If} $1 == '"'
        StrCpy $0 $0 -1 1
      ${EndIf}
      ${GetParent} "$0" $0
    ${EndIf}
  ${EndIf}
  ${If} $0 != ""
  ${AndIf} ${FileExists} "$0\studio\__init__.py"
  ${AndIf} ${FileExists} "$0\app.py"
  ${AndIf} ${FileExists} "$0\Uninstall.exe"
    StrCpy $INSTDIR $0
  ${ElseIfNot} ${FileExists} "$INSTDIR\app.py"
    IfFileExists "$LOCALAPPDATA\Programs\SoulX Singer Studio\Uninstall.exe" 0 +2
      StrCpy $INSTDIR "$LOCALAPPDATA\Programs\SoulX Singer Studio"
  ${EndIf}
FunctionEnd

; Stage on the destination volume. Only replace the files and folders owned by
; our uninstaller, leaving recordings, settings and unrelated siblings alone.
!macro Owned action
  !insertmacro ${action} "python"
  !insertmacro ${action} "tools"
  !insertmacro ${action} "engine"
  !insertmacro ${action} "studio"
  !insertmacro ${action} "design\draw.json"
  !insertmacro ${action} "app.py"
  !insertmacro ${action} "README.md"
  !insertmacro ${action} "NOTICE"
  !insertmacro ${action} "LICENSE"
  !insertmacro ${action} "Uninstall.exe"
!macroend

!macro AvoidConflict item
  IfFileExists "$INSTDIR\${item}" other
!macroend
!macro MoveOld item
  ${If} ${FileExists} "$INSTDIR\${item}"
    ClearErrors
    Rename "$INSTDIR\${item}" "$stage\old\${item}"
    IfErrors restore
  ${EndIf}
!macroend
!macro MoveNew item
  ClearErrors
  Rename "$stage\new\${item}" "$INSTDIR\${item}"
  IfErrors rollback
!macroend
!macro MoveBack item
  ${IfNot} ${FileExists} "$stage\new\${item}"
    Rename "$INSTDIR\${item}" "$stage\new\${item}"
  ${EndIf}
!macroend
!macro RestoreOld item
  ${If} ${FileExists} "$stage\old\${item}"
    Rename "$stage\old\${item}" "$INSTDIR\${item}"
  ${EndIf}
!macroend
!macro CheckLock item
  ${If} ${FileExists} "$INSTDIR\${item}"
    System::Call 'kernel32::CreateFileW(w "$INSTDIR\${item}", i 0x40000000, i 7, p 0, i 3, i 0, p 0) p.r0'
    ${If} $0 P= -1
      Goto busy
    ${EndIf}
    System::Call 'kernel32::CloseHandle(p r0)'
  ${EndIf}
!macroend

Function CheckRunning
check:
  !insertmacro CheckLock "python\pythonw.exe"
  !insertmacro CheckLock "python\python.exe"
  !insertmacro CheckLock "python\python310.dll"
  !insertmacro CheckLock "tools\uv.exe"
  Return
busy:
  MessageBox MB_RETRYCANCEL|MB_ICONEXCLAMATION "$(Busy)" /SD IDCANCEL IDRETRY check
  Abort
FunctionEnd

Function .onInstFailed
  ${If} $stage != ""
    RMDir /r "$stage"
  ${EndIf}
FunctionEnd

Section
  ; The folder picker may append the application name to a selected custom path.
  ${GetParent} "$INSTDIR" $0
  ${If} $INSTDIR == "$0\Loxi Singer Studio"
  ${AndIf} ${FileExists} "$0\studio\__init__.py"
  ${AndIf} ${FileExists} "$0\app.py"
  ${AndIf} ${FileExists} "$0\Uninstall.exe"
    StrCpy $INSTDIR $0
  ${EndIf}
  ${IfNot} ${FileExists} "$INSTDIR\studio\__init__.py"
  ${OrIfNot} ${FileExists} "$INSTDIR\app.py"
  ${OrIfNot} ${FileExists} "$INSTDIR\Uninstall.exe"
    !insertmacro Owned AvoidConflict
  ${EndIf}
  Call CheckRunning
  ClearErrors
  SetOutPath "$INSTDIR"
  IfErrors busy
  GetTempFileName $stage "$INSTDIR"
  IfErrors busy
  Delete "$stage"
  CreateDirectory "$stage\old\design"
  SetOutPath "$stage\new"
  IfErrors busy
  File /r "${PAYLOAD}/*"
  WriteUninstaller "$stage\new\Uninstall.exe"
  SetOutPath "$INSTDIR"
  CreateDirectory "$INSTDIR\design"
  IfErrors busy
retry:
  Call CheckRunning
  !insertmacro Owned MoveOld
  !insertmacro Owned MoveNew
  RMDir /r "$stage"
  StrCpy $stage ""
  Goto installed
rollback:
  ClearErrors
  !insertmacro Owned MoveBack
  IfErrors recovery
restore:
  ClearErrors
  !insertmacro Owned RestoreOld
  IfErrors recovery
busy:
  ${If} $stage != ""
  ${AndIf} ${FileExists} "$stage\new\Uninstall.exe"
    MessageBox MB_RETRYCANCEL|MB_ICONEXCLAMATION "$(Busy)" /SD IDCANCEL IDRETRY retry
  ${Else}
    MessageBox MB_OK|MB_ICONSTOP "$(Busy)" /SD IDOK
  ${EndIf}
  Abort
recovery:
  MessageBox MB_OK|MB_ICONSTOP "$(Restore)" /SD IDOK
  StrCpy $stage ""
  Abort
other:
  MessageBox MB_OK|MB_ICONSTOP "$(Other)" /SD IDOK
  Abort
installed:
  ${If} $INSTDIR == "$LOCALAPPDATA\Programs\SoulX Singer Studio"
    Delete "$DESKTOP\SoulX Singer Studio.lnk"
    Delete "$SMPROGRAMS\SoulX Singer Studio\SoulX Singer Studio.lnk"
    RMDir "$SMPROGRAMS\SoulX Singer Studio"
  ${EndIf}
  CreateDirectory "$SMPROGRAMS\Loxi Singer Studio"
  CreateShortcut "$SMPROGRAMS\Loxi Singer Studio\Loxi Singer Studio.lnk" "$INSTDIR\python\pythonw.exe" '"$INSTDIR\app.py"' "$INSTDIR\studio\assets\loxi.ico"
  CreateShortcut "$DESKTOP\Loxi Singer Studio.lnk" "$INSTDIR\python\pythonw.exe" '"$INSTDIR\app.py"' "$INSTDIR\studio\assets\loxi.ico"
!ifdef REVIEW
  CreateShortcut "$SMPROGRAMS\Loxi Singer Studio\Preview A.lnk" "$INSTDIR\python\pythonw.exe" '"$INSTDIR\app.py" --design A'
  CreateShortcut "$SMPROGRAMS\Loxi Singer Studio\Preview B.lnk" "$INSTDIR\python\pythonw.exe" '"$INSTDIR\app.py" --design B'
  CreateShortcut "$SMPROGRAMS\Loxi Singer Studio\Preview C.lnk" "$INSTDIR\python\pythonw.exe" '"$INSTDIR\app.py" --design C'
  CreateShortcut "$SMPROGRAMS\Loxi Singer Studio\Preview D.lnk" "$INSTDIR\python\pythonw.exe" '"$INSTDIR\app.py" --design D'
!endif
  ; Register only after the upgrade commits. Respect existing associations and UserChoice.
  WriteRegStr HKCU "${PROJECTKEY}" "" "Loxi Singer Studio Project"
  WriteRegStr HKCU "${PROJECTKEY}\Application" "ApplicationName" "Loxi Singer Studio"
  WriteRegStr HKCU "${PROJECTKEY}\DefaultIcon" "" '"$INSTDIR\studio\assets\loxi.ico",0'
  WriteRegStr HKCU "${PROJECTKEY}\shell\open\command" "" '"$INSTDIR\python\pythonw.exe" -Es "$INSTDIR\app.py" -- "%1"'
  ReadRegStr $0 HKCR ".sxstudio" ""
  ${If} $0 == ""
    WriteRegStr HKCU "${EXTKEY}" "" "${PROJECTID}"
  ${EndIf}
  WriteRegStr HKCU "${EXTKEY}\OpenWithProgids" "${PROJECTID}" ""
  System::Call 'shell32::SHChangeNotify(i 0x08000000, i 0, p 0, p 0)'
  WriteRegStr HKCU "${APPKEY}" "InstallLocation" "$INSTDIR"
  WriteRegStr HKCU "${APPKEY}" "DisplayName" "Loxi Singer Studio"
  WriteRegStr HKCU "${APPKEY}" "DisplayIcon" "$INSTDIR\studio\assets\loxi.ico"
  WriteRegStr HKCU "${APPKEY}" "DisplayVersion" "1.0.0"
  WriteRegStr HKCU "${APPKEY}" "UninstallString" '"$INSTDIR\Uninstall.exe"'
SectionEnd
Section "Uninstall"
  Delete "$DESKTOP\Loxi Singer Studio.lnk"
  Delete "$SMPROGRAMS\Loxi Singer Studio\Loxi Singer Studio.lnk"
  Delete "$SMPROGRAMS\Loxi Singer Studio\Preview ?.lnk"
  RMDir "$SMPROGRAMS\Loxi Singer Studio"
  ReadRegStr $0 HKCU "${PROJECTKEY}\shell\open\command" ""
  ${If} $0 == '"$INSTDIR\python\pythonw.exe" -Es "$INSTDIR\app.py" -- "%1"'
    ReadRegStr $1 HKCU "${EXTKEY}" ""
    ${If} $1 == "${PROJECTID}"
      DeleteRegValue HKCU "${EXTKEY}" ""
    ${EndIf}
    DeleteRegValue HKCU "${EXTKEY}\OpenWithProgids" "${PROJECTID}"
    DeleteRegKey /ifempty HKCU "${EXTKEY}\OpenWithProgids"
    DeleteRegKey /ifempty HKCU "${EXTKEY}"
    DeleteRegKey HKCU "${PROJECTKEY}"
    System::Call 'shell32::SHChangeNotify(i 0x08000000, i 0, p 0, p 0)'
  ${EndIf}
  DeleteRegKey HKCU "${APPKEY}"
  ; Only remove application-owned files and subdirectories.
  RMDir /r "$INSTDIR\python"
  Delete "$INSTDIR\design\draw.json"
  RMDir "$INSTDIR\design"
  RMDir /r "$INSTDIR\engine"
  RMDir /r "$INSTDIR\studio"
  RMDir /r "$INSTDIR\tools"
  Delete "$INSTDIR\app.py"
  Delete "$INSTDIR\README.md"
  Delete "$INSTDIR\NOTICE"
  Delete "$INSTDIR\LICENSE"
  Delete "$INSTDIR\Uninstall.exe"
  RMDir "$INSTDIR"
SectionEnd

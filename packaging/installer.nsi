Unicode true
!ifdef RELEASE
  !define PRODUCT "Prawn"
  !define APPID "Prawn"
  !define OUTPUT "release"
  !define MUI_WELCOMEPAGE_TEXT "Prawn helps you study on your own computer. On first launch, connect to the internet to download a model. After setup you can chat offline.$\r$\n$\r$\nPrawn installs for your Windows account and adds a Start menu shortcut."
  !include "work\runtime.nsh"
!else
  !define PRODUCT "Prawn Preview"
  !define APPID "PrawnPreview"
  !define OUTPUT "dist"
  !define MUI_WELCOMEPAGE_TEXT "Try a few sample study questions offline. This preview uses scripted answers. It does not include an AI model.$\r$\n$\r$\nPrawn installs for your Windows account and adds a Start menu shortcut."
!endif
Name "${PRODUCT}"
!ifdef SMOKE
  OutFile "work\SmokeSetup.exe"
!else
  OutFile "${OUTPUT}\PrawnSetup.exe"
!endif
RequestExecutionLevel user
!ifdef SMOKE
  InstallDir "$EXEDIR\SmokeApp"
!else
  InstallDir "$LOCALAPPDATA\Programs\${APPID}"
!endif
SetCompressor /SOLID lzma
!include "MUI2.nsh"
!define KEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\${APPID}"
!define MUI_WELCOMEPAGE_TITLE "Install ${PRODUCT}"
!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_INSTFILES
!define MUI_FINISHPAGE_RUN "$INSTDIR\Prawn.exe"
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "English"

Section
  SetShellVarContext current
  SetOutPath "$INSTDIR"
  File "${OUTPUT}\Prawn.exe"
!ifdef RELEASE
  !insertmacro AddRuntime
  SetOutPath "$INSTDIR"
!endif
  WriteUninstaller "$INSTDIR\Uninstall.exe"
!ifdef SMOKE
  CreateShortcut "$INSTDIR\${PRODUCT}.lnk" "$INSTDIR\Prawn.exe"
!else
  CreateShortcut "$SMPROGRAMS\${PRODUCT}.lnk" "$INSTDIR\Prawn.exe"
  WriteRegStr HKCU "${KEY}" "DisplayName" "${PRODUCT}"
  WriteRegStr HKCU "${KEY}" "DisplayIcon" "$INSTDIR\Prawn.exe"
  WriteRegStr HKCU "${KEY}" "UninstallString" '"$INSTDIR\Uninstall.exe"'
  WriteRegDWORD HKCU "${KEY}" "NoModify" 1
  WriteRegDWORD HKCU "${KEY}" "NoRepair" 1
!endif
SectionEnd

Section "Uninstall"
  SetShellVarContext current
  ClearErrors
!ifdef RELEASE
  !insertmacro RemoveRuntime
!endif
  Delete "$INSTDIR\Prawn.exe"
  IfErrors 0 +3
    MessageBox MB_OK "Close Prawn, then run the uninstaller again." /SD IDOK
    Abort
!ifdef SMOKE
  Delete "$INSTDIR\${PRODUCT}.lnk"
!else
  Delete "$SMPROGRAMS\${PRODUCT}.lnk"
  DeleteRegKey HKCU "${KEY}"
!endif
  Delete "$INSTDIR\Uninstall.exe"
  RMDir "$INSTDIR"
SectionEnd

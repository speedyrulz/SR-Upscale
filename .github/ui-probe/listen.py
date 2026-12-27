"""TEMPORARY (UI audit): writes down what programs tell screen readers (UI Automation notifications)."""
import sys, time
sys.coinit_flags = 0
import comtypes, comtypes.client
comtypes.client.GetModule('UIAutomationCore.dll')
from comtypes.gen import UIAutomationClient as U
out = open(sys.argv[1], 'w', encoding='utf-8')
class Heard(comtypes.COMObject):
    _com_interfaces_ = [U.IUIAutomationNotificationEventHandler]
    def HandleNotificationEvent(self, sender, kind, processing, text, activity):
        out.write(f'{time.strftime("%H:%M:%S")} [{activity}] {text}\n'); out.flush()
        return 0
a = comtypes.client.CreateObject('{e22ad333-b25f-460c-83d0-0581107395c9}', interface=U.IUIAutomation5)
h = Heard()
a.AddNotificationEventHandler(a.GetRootElement(), 4, None, h)
out.write('listening\n'); out.flush()
time.sleep(1500)

package workshop

import (
	"testing"
	"time"
)

// TestTextTypedWhileAnAddIsOnItsWayIsKept (Codex P2 on #544, widgets.js:50): the item field stays editable while an
// add waits for the Desktop's reply. Text typed for the next item in that time is not cleared when the reply arrives.
func TestTextTypedWhileAnAddIsOnItsWayIsKept(t *testing.T) {
	f := newBrowserFixture(t)
	tablet := f.join("Tablette")
	f.create(tablet, `Créer un workspace "Courses" avec une liste "Épicerie"`)
	tablet.until("add enabled", `document.querySelector('#widget-host [data-item-add]')?.disabled===false`)
	field := `document.querySelector('#widget-host [data-item-text]')`

	hold := make(chan struct{})
	f.holdActions.Store(&hold)
	before := f.actions.Load()
	tablet.evalInto(`(()=>{const f=`+field+`;f.focus();f.select();return true})()`, nil)
	tablet.call("Input.insertText", map[string]any{"text": "Lait"})
	tablet.evalInto(`(()=>{document.querySelector('#widget-host [data-item-add]').click();return true})()`, nil)
	deadline := time.Now().Add(20 * time.Second)
	for f.actions.Load() == before {
		if time.Now().After(deadline) {
			t.Fatal("the add never left")
		}
		time.Sleep(50 * time.Millisecond)
	}
	tablet.evalInto(`(()=>{const f=`+field+`;f.focus();f.select();return true})()`, nil)
	tablet.call("Input.insertText", map[string]any{"text": "Pain"})
	tablet.until("the next item typed while the add is on its way", field+`.value==='Pain'`)
	f.holdActions.Store(nil)
	close(hold)

	tablet.until("the first item is added", `[...document.querySelectorAll('#widget-host [data-item] .item-text')].some(e=>e.textContent==='Lait')`)
	time.Sleep(500 * time.Millisecond)
	var draft string
	tablet.evalInto(field+`.value`, &draft)
	if draft != "Pain" {
		t.Fatalf("text typed while the add was on its way must be kept: field holds %q", draft)
	}
}

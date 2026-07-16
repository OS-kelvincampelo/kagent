package runner

import (
	"context"
	"iter"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/kagent-dev/kagent/go/api/adk"
	adkagent "google.golang.org/adk/v2/agent"
	adkmemory "google.golang.org/adk/v2/memory"
	adksession "google.golang.org/adk/v2/session"
)

// mockMemory must satisfy the ADK agent.Memory interface consumed by the auto-save plugin.
var _ adkagent.Memory = (*mockMemory)(nil)

func intPtr(i int) *int { return &i }

func TestResolveMemoryAutoSaveInterval(t *testing.T) {
	tests := []struct {
		name string
		mem  *adk.MemoryConfig
		want int
	}{
		{
			name: "nil memory config uses default",
			mem:  nil,
			want: defaultMemoryAutoSaveInterval,
		},
		{
			name: "nil interval uses default",
			mem:  &adk.MemoryConfig{},
			want: defaultMemoryAutoSaveInterval,
		},
		{
			name: "zero interval uses default",
			mem:  &adk.MemoryConfig{AutoSaveInterval: intPtr(0)},
			want: defaultMemoryAutoSaveInterval,
		},
		{
			name: "negative interval uses default",
			mem:  &adk.MemoryConfig{AutoSaveInterval: intPtr(-3)},
			want: defaultMemoryAutoSaveInterval,
		},
		{
			name: "positive interval is honored",
			mem:  &adk.MemoryConfig{AutoSaveInterval: intPtr(10)},
			want: 10,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := resolveMemoryAutoSaveInterval(tt.mem); got != tt.want {
				t.Errorf("resolveMemoryAutoSaveInterval() = %d, want %d", got, tt.want)
			}
		})
	}
}

func TestMaybeAutoSaveSessionToMemory(t *testing.T) {
	tests := []struct {
		name       string
		userTurns  int
		otherTurns int // non-user events interleaved (must not be counted)
		interval   int
		saveErr    error
		wantSaved  bool
	}{
		{name: "below interval does not save", userTurns: 3, interval: 5, wantSaved: false},
		{name: "exactly at interval saves", userTurns: 5, interval: 5, wantSaved: true},
		{name: "multiple of interval saves", userTurns: 10, interval: 5, wantSaved: true},
		{name: "between multiples does not save", userTurns: 7, interval: 5, wantSaved: false},
		{name: "zero user turns does not save", userTurns: 0, interval: 5, wantSaved: false},
		{name: "custom interval of one saves every turn", userTurns: 1, interval: 1, wantSaved: true},
		{name: "non-user events are not counted", userTurns: 4, otherTurns: 6, interval: 5, wantSaved: false},
		{name: "save error is swallowed (still counted as attempted)", userTurns: 5, interval: 5, saveErr: errBoom, wantSaved: true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			sess := newMockSession("sess-1", "user-1", buildEvents(tt.userTurns, tt.otherTurns))
			mem := &mockMemory{err: tt.saveErr}

			maybeAutoSaveSessionToMemory(context.Background(), logr.Discard(), mem, sess, tt.interval)

			if tt.wantSaved && mem.calls != 1 {
				t.Errorf("expected exactly one AddSessionToMemory call, got %d", mem.calls)
			}
			if !tt.wantSaved && mem.calls != 0 {
				t.Errorf("expected no AddSessionToMemory call, got %d", mem.calls)
			}
			if tt.wantSaved && mem.lastSession != nil && mem.lastSession.ID() != "sess-1" {
				t.Errorf("saved wrong session: got %q, want %q", mem.lastSession.ID(), "sess-1")
			}
		})
	}
}

func TestMaybeAutoSaveSessionToMemory_NilGuards(t *testing.T) {
	sess := newMockSession("sess-1", "user-1", buildEvents(5, 0))

	// nil memory: must not panic and obviously cannot save.
	maybeAutoSaveSessionToMemory(context.Background(), logr.Discard(), nil, sess, 5)

	// nil session: must not panic.
	mem := &mockMemory{}
	maybeAutoSaveSessionToMemory(context.Background(), logr.Discard(), mem, nil, 5)
	if mem.calls != 0 {
		t.Errorf("expected no save with nil session, got %d", mem.calls)
	}

	// non-positive interval: must not save (avoids modulo-by-zero).
	maybeAutoSaveSessionToMemory(context.Background(), logr.Discard(), mem, sess, 0)
	if mem.calls != 0 {
		t.Errorf("expected no save with zero interval, got %d", mem.calls)
	}
}

// buildEvents returns userTurns events authored by "user" plus otherTurns events
// authored by the agent, so tests can assert only user turns are counted.
func buildEvents(userTurns, otherTurns int) []*adksession.Event {
	events := make([]*adksession.Event, 0, userTurns+otherTurns)
	for i := 0; i < userTurns; i++ {
		events = append(events, &adksession.Event{Author: "user"})
	}
	for i := 0; i < otherTurns; i++ {
		events = append(events, &adksession.Event{Author: "assistant"})
	}
	return events
}

var errBoom = errBoomType("boom")

type errBoomType string

func (e errBoomType) Error() string { return string(e) }

// mockMemory implements the subset of google.golang.org/adk/v2/agent.Memory used by
// maybeAutoSaveSessionToMemory.
type mockMemory struct {
	calls       int
	lastSession adksession.Session
	err         error
}

func (m *mockMemory) AddSessionToMemory(_ context.Context, s adksession.Session) error {
	m.calls++
	m.lastSession = s
	return m.err
}

func (m *mockMemory) SearchMemory(_ context.Context, _ string) (*adkmemory.SearchResponse, error) {
	return &adkmemory.SearchResponse{}, nil
}

// mockSession / mockEvents implement google.golang.org/adk/v2/session interfaces.
type mockSession struct {
	id     string
	userID string
	events *mockEvents
}

func newMockSession(id, userID string, events []*adksession.Event) *mockSession {
	return &mockSession{id: id, userID: userID, events: &mockEvents{events: events}}
}

func (m *mockSession) ID() string                { return m.id }
func (m *mockSession) UserID() string            { return m.userID }
func (m *mockSession) AppName() string           { return "test-app" }
func (m *mockSession) State() adksession.State   { return nil }
func (m *mockSession) Events() adksession.Events { return m.events }
func (m *mockSession) LastUpdateTime() time.Time { return time.Time{} }

type mockEvents struct {
	events []*adksession.Event
}

func (m *mockEvents) All() iter.Seq[*adksession.Event] {
	return func(yield func(*adksession.Event) bool) {
		for _, e := range m.events {
			if !yield(e) {
				return
			}
		}
	}
}

func (m *mockEvents) Len() int { return len(m.events) }

func (m *mockEvents) At(i int) *adksession.Event {
	if i < 0 || i >= len(m.events) {
		return nil
	}
	return m.events[i]
}

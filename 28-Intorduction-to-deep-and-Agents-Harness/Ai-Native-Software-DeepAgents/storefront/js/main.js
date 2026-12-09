// Starts the Owner Console: the chat on the left, the Store Snapshot on the right, and the link between them.
import { startChat, ask } from "./chat.js";
import { startSnapshot, onAsk, loadSnapshot } from "./snapshot.js";

onAsk(ask);       // a card button = a request typed into the chat for the owner
startSnapshot();
startChat({
  chatUrl: "/api/chat", resumeUrl: "/api/resume",
  threadKey: "thread_id", defaultThread: "owner-1",
  cardMode: "owner",
  onDone: loadSnapshot,   // after every agent run, refresh the snapshot
});

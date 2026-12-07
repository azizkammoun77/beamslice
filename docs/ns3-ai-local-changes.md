# Local changes to contrib/ai (ns3-ai) - a-plus-b bring-up, 2026-12-07

No files under src/ were touched. No venv packages were added/removed/upgraded
(protobuf 7.36.2 kept). Rebuild after reverting:
  cmake --build cmake-cache -j 8 --target ns3ai_apb_py_stru ns3ai_apb_py_vec ns3ai_apb_gym

| # | File | What | Why |
|---|------|------|-----|
| 1 | python_utils/ns3ai_utils.py | Experiment default segName "ns3-ai" -> "ns3-ai_single_trial" | C++ BuildSegmentName() opens "ns3-ai_" + trialName (default "single_trial"); Python created "ns3-ai", so C++ open_only threw ENOENT ("No such file or directory") |
| 2 | examples/a-plus-b/CMakeLists.txt | target_link_libraries(ns3ai_apb_py_{vec,stru} PRIVATE ${libai}) | pybind modules were linked to no ns-3 lib; ns-3 headers reference ns3::Time::StaticInit() (core) -> undefined symbol at import. Same pattern as rl-tcp/lte-cqi bindings |
| 3 | model/gym-interface/py/ns3ai_gym_env/envs/__init__.py | Import Ns3MultiAgentEnv only if ray is installed | Unconditional import of ray.rllib (not in install_requires) broke even the single-agent env with ModuleNotFoundError |
| 4 | examples/a-plus-b/use-gym/apb.cc | Box spaces/containers uint32_t -> int32_t | Python Ns3Env raises NotImplementedError for UINT boxes ("Use int instead!") |
| 5 | examples/a-plus-b/use-gym/apb.py | done = terminated or truncated | Sim end arrives as truncated (reason SimulationEnd); checking only terminated made Python call step() again and block forever, leaving /dev/shm/ns3-ai_single_trial behind |

## Diffs (original -> new)

```diff
--- a/python_utils/ns3ai_utils.py
+++ b/python_utils/ns3ai_utils.py
@@ -124,7 +124,11 @@
         useVector=False,
         vectorSize=None,
         shmSize=4096,
-        segName: str = "ns3-ai",
+        # Must equal the C++ side's Ns3AiMsgInterface::BuildSegmentName(),
+        # which is "ns3-ai" + "_" + trial name (default "single_trial").
+        # A plain "ns3-ai" makes the C++ open_only fail with
+        # "No such file or directory".
+        segName: str = "ns3-ai_single_trial",
     ):
         if self._created:
             raise Exception('ns3ai_utils: Error: Experiment is singleton')
```

```diff
--- a/examples/a-plus-b/CMakeLists.txt
+++ b/examples/a-plus-b/CMakeLists.txt
@@ -4,6 +4,8 @@
         LIBRARIES_TO_LINK ${libai}
 )
 pybind11_add_module(ns3ai_apb_py_vec use-msg-vec/apb_py.cc)
+# Link ns-3 (ai -> core): headers pull in ns3::Time::StaticInit()
+target_link_libraries(ns3ai_apb_py_vec PRIVATE ${libai})
 set_target_properties(ns3ai_apb_py_vec PROPERTIES
         LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/use-msg-vec)
 
@@ -13,6 +15,8 @@
         LIBRARIES_TO_LINK ${libai}
 )
 pybind11_add_module(ns3ai_apb_py_stru use-msg-stru/apb_py.cc)
+# Link ns-3 (ai -> core): headers pull in ns3::Time::StaticInit()
+target_link_libraries(ns3ai_apb_py_stru PRIVATE ${libai})
 set_target_properties(ns3ai_apb_py_stru PROPERTIES
         LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/use-msg-stru)
 
```

```diff
--- a/model/gym-interface/py/ns3ai_gym_env/envs/__init__.py
+++ b/model/gym-interface/py/ns3ai_gym_env/envs/__init__.py
@@ -1,4 +1,13 @@
 from ns3ai_gym_env.envs.ns3_environment import Ns3Env
-from ns3ai_gym_env.envs.ns3_multi_agent_environment import Ns3MultiAgentEnv
 
-__all__ = ["Ns3Env", "Ns3MultiAgentEnv"]
+__all__ = ["Ns3Env"]
+
+# The multi-agent env depends on ray[rllib], which is not a declared
+# dependency (see setup.py). Import it only if ray is installed, so the
+# single-agent env (ns3ai_gym_env/Ns3-v0) works without ray.
+try:
+    from ns3ai_gym_env.envs.ns3_multi_agent_environment import Ns3MultiAgentEnv
+
+    __all__.append("Ns3MultiAgentEnv")
+except ImportError:
+    pass
```

```diff
--- a/examples/a-plus-b/use-gym/apb.cc
+++ b/examples/a-plus-b/use-gym/apb.cc
@@ -87,7 +87,7 @@
 ApbEnv::GetActionSpace()
 {
     std::vector<uint32_t> shape = {1};
-    std::string dtype = TypeNameGet<uint32_t>();
+    std::string dtype = TypeNameGet<int32_t>(); // Python gym env rejects uint spaces
     Ptr<OpenGymBoxSpace> box = CreateObject<OpenGymBoxSpace>(0, 20, shape, dtype);
     return box;
 }
@@ -96,7 +96,7 @@
 ApbEnv::GetObservationSpace()
 {
     std::vector<uint32_t> shape = {2};
-    std::string dtype = TypeNameGet<uint32_t>();
+    std::string dtype = TypeNameGet<int32_t>(); // Python gym env rejects uint spaces
     Ptr<OpenGymBoxSpace> box = CreateObject<OpenGymBoxSpace>(0, 10, shape, dtype);
     return box;
 }
@@ -111,7 +111,7 @@
 ApbEnv::GetObservation()
 {
     std::vector<uint32_t> shape = {2};
-    Ptr<OpenGymBoxContainer<uint32_t>> box = CreateObject<OpenGymBoxContainer<uint32_t>>(shape);
+    Ptr<OpenGymBoxContainer<int32_t>> box = CreateObject<OpenGymBoxContainer<int32_t>>(shape);
 
     box->AddValue(m_a);
     box->AddValue(m_b);
@@ -134,7 +134,7 @@
 bool
 ApbEnv::ExecuteActions(Ptr<OpenGymDataContainer> action)
 {
-    Ptr<OpenGymBoxContainer<uint32_t>> box = DynamicCast<OpenGymBoxContainer<uint32_t>>(action);
+    Ptr<OpenGymBoxContainer<int32_t>> box = DynamicCast<OpenGymBoxContainer<int32_t>>(action);
     m_sum = box->GetValue(0);
     return true;
 }
```

```diff
--- a/examples/a-plus-b/use-gym/apb.py
+++ b/examples/a-plus-b/use-gym/apb.py
@@ -56,7 +56,10 @@
         action = agent.get_action(obs, reward, info, done)
         # print("---action: ", action)
 
-        obs, reward, done, _, info = env.step(action)
+        obs, reward, terminated, truncated, info = env.step(action)
+        # Simulation end is reported as truncated (reason SimulationEnd),
+        # not terminated; checking only terminated would block forever.
+        done = terminated or truncated
         # print("---obs, reward, done, info: ", obs, reward, done, info)
 
         if done:
```

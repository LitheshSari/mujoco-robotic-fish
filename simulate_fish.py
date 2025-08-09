import mujoco
import mujoco.viewer
import numpy as np
import time

def main():
    # 加载模型
    model_path = "/home/pan/code/ellipfish_description2/urdf/fish.xml"
    model = mujoco.MjModel.from_xml_path(model_path)
    data = mujoco.MjData(model)

    # 打印关节和执行器信息
    print("模型中的关节:")
    for i in range(model.njnt):
        joint_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
        joint_type = model.jnt_type[i]
        print(f"关节 {i}: {joint_name}, 类型: {joint_type}")
    
    print("\n模型中的执行器:")
    for i in range(model.nu):
        actuator_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
        print(f"执行器 {i}: {actuator_name}")
    
    print(f"\n模型状态维度:")
    print(f"关节数量 (njnt): {model.njnt}")
    print(f"位置状态维度 (nq): {model.nq}")
    print(f"速度状态维度 (nv): {model.nv}")
    print(f"执行器数量 (nu): {model.nu}")
    
    # 查找关节索引
    joint1_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "fish_joint1")
    joint2_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "fish_joint2")
    print(f"\nfish_joint1 ID: {joint1_id}")
    print(f"fish_joint2 ID: {joint2_id}")
    
    # 检查关节DOF索引
    if joint1_id >= 0:
        joint1_qpos_adr = model.jnt_qposadr[joint1_id]
        joint1_dof_adr = model.jnt_dofadr[joint1_id]
        print(f"fish_joint1 qpos地址: {joint1_qpos_adr}, dof地址: {joint1_dof_adr}")
    
    if joint2_id >= 0:
        joint2_qpos_adr = model.jnt_qposadr[joint2_id]
        joint2_dof_adr = model.jnt_dofadr[joint2_id]
        print(f"fish_joint2 qpos地址: {joint2_qpos_adr}, dof地址: {joint2_dof_adr}")
    
    print("\n" + "="*60)
    
    # PD控制器参数
    kp1, kd1 = 40.0, 0.1   # fish_joint1的PD参数
    kp2, kd2 = 100.0, 0.3   # fish_joint2的PD参数
    
    # 仿真参数
    amplitude1 = 0.1       # fish_joint1幅度
    amplitude2 = 0.4       # fish_joint2幅度  
    frequency = 2.5        # 频率 (Hz)
    phase_offset = np.pi/4 # 相位差

    # 启动查看器
    with mujoco.viewer.launch_passive(model, data) as viewer:
        # 重置仿真
        mujoco.mj_resetData(model, data)
        
        start_time = time.time()
        
        while viewer.is_running():
            # 计算当前时间
            current_time = time.time() - start_time
            
            # 计算目标角度（正弦轨迹）
            target_angle1 = amplitude1 * np.sin(2 * np.pi * frequency * current_time)
            target_angle2 = amplitude2 * np.sin(2 * np.pi * frequency * current_time + phase_offset)
            
            # 获取当前关节角度和角速度 - 使用正确的地址索引
            joint1_qpos_adr = model.jnt_qposadr[joint1_id]
            joint1_dof_adr = model.jnt_dofadr[joint1_id]
            current_angle1 = data.qpos[joint1_qpos_adr]
            current_vel1 = data.qvel[joint1_dof_adr]
                
            joint2_qpos_adr = model.jnt_qposadr[joint2_id]
            joint2_dof_adr = model.jnt_dofadr[joint2_id]
            current_angle2 = data.qpos[joint2_qpos_adr] 
            current_vel2 = data.qvel[joint2_dof_adr]
            
            # PD控制器计算力矩
            error1 = target_angle1 - current_angle1
            error2 = target_angle2 - current_angle2
            
            torque1 = kp1 * error1 - kd1 * current_vel1
            torque2 = kp2 * error2 - kd2 * current_vel2
            
            # 限制力矩范围
            torque1 = np.clip(torque1, -20, 20)
            torque2 = np.clip(torque2, -20, 20)
            
            # 应用控制力矩
            data.ctrl[0] = torque1  # fish_joint1_motor
            data.ctrl[1] = torque2  # fish_joint2_motor
            
            # 前向动力学计算
            mujoco.mj_step(model, data)
            
            # 更新查看器
            viewer.sync()
            
            # 每100步打印一次状态信息
            if int(current_time * 10) % 50 == 0:  # 每5秒打印一次
                print(f"\n时间: {current_time:.2f}s")
                print(f"关节1 - 目标: {target_angle1:.3f}, 当前: {current_angle1:.3f}, 误差: {error1:.3f}, 速度: {current_vel1:.3f} 力矩: {torque1:.3f}")
                print(f"关节2 - 目标: {target_angle2:.3f}, 当前: {current_angle2:.3f}, 误差: {error2:.3f}, 速度: {current_vel2:.3f} 力矩: {torque2:.3f}")

            # 控制仿真速度
            time.sleep(0.001)
    
    print("仿真结束")

if __name__ == "__main__":
    main()